// Fusion-Ready E-D3DGS Deform device primitives (v2 async double-buffered + v8_split merge).
//
// Structure:
// - Standard SM80+ inline PTX cp.async.cg.shared.global helpers (zero external CUTLASS headers).
// - ED3DGSParams & ED3DGSScratchV2<TileRows>: parameter descriptor and scratchpad layout matching
//   the upstream single-kernel dual-branch E-D3DGS architecture, generalized to TileRows in {16,32,64}.
// - ed3dgs_v2_tile_device<TileRows, SyncPolicy>: single-tile dual-branch entry point obeying
//   fusion_contract.cuh (explicit named barrier, no __syncthreads()).
// - ed3dgs_residual_activate_kernel: fused coalesced residual accumulation + parameter activation
//   used after running two single-branch deform_mlp_v8_tile_device passes (ed3dgs_fused_v8_split).
//
// Usage:
//   #include "fusion_contract.cuh"
//   #include "deform_ed3dgs_device.cuh"
//   gsplat_ed3dgs::ed3dgs_v2_tile_device<16>(
//       params, scratch, tile_idx * 16, tid, gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, 128>{});

#pragma once

#include <cuda_fp16.h>
#include <mma.h>
#include <stddef.h>

#include "coloc_persistent_shell.cuh"
#include "deform_mlp_v8_device.cuh"
#include "fusion_contract.cuh"

namespace gsplat_ed3dgs {

constexpr int kWidth = 128;
constexpr int kThreadsV2 = 128;
constexpr int kMicroRows = 16;
constexpr int kActivatedStride = 136;
constexpr int kHiddenStride = 132;
constexpr int kBackboneFeatStride = 40;
constexpr int kHeads = 5;

__device__ __forceinline__ int head_width(int h) {
    return h < 2 ? 3 : (h == 2 ? 4 : (h == 3 ? 1 : 48));
}

__device__ __forceinline__ int head_offset(int h) {
    return h == 0 ? 0 : (h == 1 ? 3 : (h == 2 ? 6 : (h == 3 ? 10 : 11)));
}

__device__ __forceinline__ half relu_half(half x) {
    const half zero = __float2half_rn(0.0f);
    return __hlt(x, zero) ? zero : x;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int PendingGroups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" : : "n"(PendingGroups) : "memory");
#endif
}

struct ED3DGSParams {
    const float* base[kHeads];
    float* output[kHeads];
    const float* embeddings;   // [N, 32] FP32
    const float* backbone;     // [2, 32, 128] FP32
    const float* frame_bias;   // [2, 128] FP32
    const half* first;         // [2, 5, 128, 128] FP16 ([branch, head, out, in])
    const float* first_bias;   // [2, 5, 128] FP32
    const half* tail;          // [2, 112, 128] FP16 ([branch, head*16+out, in])
    const float* tail_bias;    // [2, 59] FP32
    int rows;
};

template <int TileRows>
struct __align__(32) ED3DGSScratchV2 {
    static_assert(TileRows >= kMicroRows && (TileRows % kMicroRows == 0),
                  "TileRows must be a positive multiple of 16");
    static constexpr int kNumChunks = TileRows / kMicroRows;
    static constexpr int kTailOutputOffset = TileRows * kActivatedStride / 2;

    float features[TileRows * 32];
    half activated[TileRows * kActivatedStride];
    float hidden[TileRows * kHiddenStride];
    float residual[TileRows * 64];

    static_assert(TileRows * kBackboneFeatStride * sizeof(half) <= sizeof(features),
                  "backbone features exceed scratch");
    static_assert(32 * kWidth * sizeof(half) <= sizeof(hidden),
                  "backbone weights exceed scratch");
    static_assert(2 * 16 * kWidth * sizeof(half) <= sizeof(hidden),
                  "two async weight stages exceed scratch");
    static_assert(kTailOutputOffset * sizeof(float) + TileRows * 48 * sizeof(half) <= sizeof(hidden),
                  "tail output overlaps compacted activations");
};

static_assert(sizeof(ED3DGSScratchV2<16>) == 18944, "M=16 scratch must match upstream 18944 B");

template <int TileRows, typename SyncPolicy>
__device__ __forceinline__ void ed3dgs_v2_backbone_wmma(
    const ED3DGSParams& p,
    ED3DGSScratchV2<TileRows>& s,
    int branch,
    int tid,
    const SyncPolicy& sync) {
    namespace wmma = nvcuda::wmma;
    constexpr int kNumChunks = TileRows / kMicroRows;

    half* weights = reinterpret_cast<half*>(s.hidden);
    const half* features = reinterpret_cast<const half*>(s.features);
    for (int e = tid; e < 32 * kWidth; e += kThreadsV2) {
        weights[e] = __float2half_rn(p.backbone[branch * 32 * kWidth + e]);
    }
    sync.sync();

    const int warp = tid >> 5;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> acc[kNumChunks][2];
#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
        wmma::fill_fragment(acc[c][0], __float2half_rn(0.0f));
        wmma::fill_fragment(acc[c][1], __float2half_rn(0.0f));
    }

#pragma unroll
    for (int k = 0; k < 32; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[kNumChunks];
#pragma unroll
        for (int c = 0; c < kNumChunks; ++c) {
            wmma::load_matrix_sync(
                a[c], features + c * kMicroRows * kBackboneFeatStride + k, kBackboneFeatStride);
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int column = warp * 16 + q * 64;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
            wmma::load_matrix_sync(b, weights + k * kWidth + column, kWidth);
#pragma unroll
            for (int c = 0; c < kNumChunks; ++c) {
                wmma::mma_sync(acc[c][q], a[c], b, acc[c][q]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int column = warp * 16 + q * 64;
            wmma::store_matrix_sync(
                s.activated + c * kMicroRows * kActivatedStride + column,
                acc[c][q],
                kActivatedStride,
                wmma::mem_row_major);
        }
    }
    sync.sync();

    const half bias = __float2half_rn(p.frame_bias[branch * kWidth + tid]);
#pragma unroll
    for (int row = 0; row < TileRows; ++row) {
        const half v = __hadd_rn(s.activated[row * kActivatedStride + tid], bias);
        s.activated[row * kActivatedStride + tid] = relu_half(v);
    }
}

__device__ __forceinline__ void ed3dgs_v2_stage_first_weights(
    half* dst,
    const half* weight,
    int k,
    int tid) {
#pragma unroll
    for (int vec = tid; vec < kWidth * 2; vec += kThreadsV2) {
        const int column = vec >> 1;
        const int offset = (vec & 1) * 8;
        cp_async_cg_16(dst + column * 16 + offset, weight + column * kWidth + k + offset);
    }
}

template <int TileRows, typename SyncPolicy>
__device__ __forceinline__ void ed3dgs_v2_first_head_async(
    ED3DGSScratchV2<TileRows>& s,
    const half* weight,
    int tid,
    const SyncPolicy& sync) {
    namespace wmma = nvcuda::wmma;
    constexpr int kNumChunks = TileRows / kMicroRows;

    half* stages = reinterpret_cast<half*>(s.hidden);
    const int warp = tid >> 5;

    wmma::fragment<wmma::accumulator, 16, 16, 16, half> acc[kNumChunks][2];
#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
        wmma::fill_fragment(acc[c][0], __float2half_rn(0.0f));
        wmma::fill_fragment(acc[c][1], __float2half_rn(0.0f));
    }

    ed3dgs_v2_stage_first_weights(stages, weight, 0, tid);
    cp_async_commit();

#pragma unroll 1
    for (int step = 0; step < kWidth / 16; ++step) {
        cp_async_wait<0>();
        sync.sync();
        half* current = stages + (step & 1) * 16 * kWidth;
        if (step + 1 < kWidth / 16) {
            ed3dgs_v2_stage_first_weights(
                stages + ((step + 1) & 1) * 16 * kWidth, weight, (step + 1) * 16, tid);
            cp_async_commit();
        }

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[kNumChunks];
#pragma unroll
        for (int c = 0; c < kNumChunks; ++c) {
            wmma::load_matrix_sync(
                a[c], s.activated + c * kMicroRows * kActivatedStride + step * 16, kActivatedStride);
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int column = warp * 16 + q * 64;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
            wmma::load_matrix_sync(b, current + column * 16, 16);
#pragma unroll
            for (int c = 0; c < kNumChunks; ++c) {
                wmma::mma_sync(acc[c][q], a[c], b, acc[c][q]);
            }
        }
    }

    // All warps must finish reading staged weights before aliasing output into stages.
    sync.sync();
#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            wmma::store_matrix_sync(
                stages + c * kMicroRows * kActivatedStride + warp * 16 + q * 64,
                acc[c][q],
                kActivatedStride,
                wmma::mem_row_major);
        }
    }
}

template <int TileRows>
__device__ __forceinline__ void ed3dgs_v2_bias_relu_head(
    ED3DGSScratchV2<TileRows>& s,
    const float* bias,
    int tid) {
    half* compact = reinterpret_cast<half*>(s.hidden);
    const half b = __float2half_rn(bias[tid]);
#pragma unroll
    for (int row = 0; row < TileRows; ++row) {
        compact[row * kActivatedStride + tid] = relu_half(__hadd_rn(compact[row * kActivatedStride + tid], b));
    }
}

template <int TileRows>
__device__ __forceinline__ void ed3dgs_v2_tail_head(
    ED3DGSScratchV2<TileRows>& s,
    const half* weight,
    int head,
    int tid) {
    namespace wmma = nvcuda::wmma;
    constexpr int kNumChunks = TileRows / kMicroRows;
    const int warp = tid >> 5;
    if (warp >= (head == 4 ? 3 : 1)) {
        return;
    }

    const int column = warp * 16;
    const half* act = reinterpret_cast<const half*>(s.hidden);
    half* tail_out = reinterpret_cast<half*>(s.hidden + ED3DGSScratchV2<TileRows>::kTailOutputOffset);

    wmma::fragment<wmma::accumulator, 16, 16, 16, half> acc[kNumChunks];
#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
        wmma::fill_fragment(acc[c], __float2half_rn(0.0f));
    }

#pragma unroll 1
    for (int k = 0; k < kWidth; k += 16) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::load_matrix_sync(b, weight + column * kWidth + k, kWidth);
#pragma unroll
        for (int c = 0; c < kNumChunks; ++c) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::load_matrix_sync(a, act + c * kMicroRows * kActivatedStride + k, kActivatedStride);
            wmma::mma_sync(acc[c], a, b, acc[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < kNumChunks; ++c) {
        wmma::store_matrix_sync(tail_out + c * kMicroRows * 48 + column, acc[c], 48, wmma::mem_row_major);
    }
}

template <int TileRows, typename SyncPolicy>
__device__ __forceinline__ void ed3dgs_v2_tile_device(
    const ED3DGSParams& p,
    ED3DGSScratchV2<TileRows>& s,
    int tile_row_begin,
    int tid,
    const SyncPolicy& sync) {
    half* features = reinterpret_cast<half*>(s.features);
    for (int e = tid; e < TileRows * kBackboneFeatStride; e += kThreadsV2) {
        const int local_row = e / kBackboneFeatStride;
        const int k = e % kBackboneFeatStride;
        const int row = tile_row_begin + local_row;
        features[e] = __float2half_rn(
            (row < p.rows && k < 32) ? p.embeddings[static_cast<size_t>(row) * 32 + k] : 0.0f);
    }

    for (int h = 0; h < kHeads; ++h) {
        const int width = head_width(h);
        const int offset = head_offset(h);
        for (int e = tid; e < TileRows * width; e += kThreadsV2) {
            const int local_row = e / width;
            const int col = e % width;
            const int row = tile_row_begin + local_row;
            s.residual[local_row * 64 + offset + col] =
                (row < p.rows) ? p.base[h][static_cast<size_t>(row) * width + col] : 0.0f;
        }
    }
    sync.sync();

    for (int branch = 0; branch < 2; ++branch) {
        ed3dgs_v2_backbone_wmma<TileRows>(p, s, branch, tid, sync);
        sync.sync();
        for (int head = 0; head < kHeads; ++head) {
            ed3dgs_v2_first_head_async<TileRows>(
                s, p.first + (branch * kHeads + head) * kWidth * kWidth, tid, sync);
            sync.sync();
            ed3dgs_v2_bias_relu_head<TileRows>(
                s, p.first_bias + (branch * kHeads + head) * kWidth, tid);
            sync.sync();
            ed3dgs_v2_tail_head<TileRows>(
                s, p.tail + (branch * 112 + head * 16) * kWidth, head, tid);
            sync.sync();

            const int width = head_width(head);
            const int offset = head_offset(head);
            const half* tail_out =
                reinterpret_cast<const half*>(s.hidden + ED3DGSScratchV2<TileRows>::kTailOutputOffset);
            for (int e = tid; e < TileRows * width; e += kThreadsV2) {
                const int local_row = e / width;
                const int col = e % width;
                const half biased = __hadd_rn(
                    tail_out[local_row * 48 + col],
                    __float2half_rn(p.tail_bias[branch * 59 + offset + col]));
                s.residual[local_row * 64 + offset + col] += __half2float(biased);
            }
            sync.sync();
        }
    }

    for (int h = 0; h < kHeads; ++h) {
        const int width = head_width(h);
        const int offset = head_offset(h);
        for (int e = tid; e < TileRows * width; e += kThreadsV2) {
            const int local_row = e / width;
            const int col = e % width;
            const int row = tile_row_begin + local_row;
            if (row >= p.rows) {
                continue;
            }
            float value = s.residual[local_row * 64 + offset + col];
            if (h == 1) {
                value = expf(value);
            } else if (h == 2) {
                const float* q = s.residual + local_row * 64 + 6;
                const float norm = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                value /= fmaxf(norm, 1e-12f);
            } else if (h == 3) {
                value = 1.0f / (1.0f + expf(-value));
            }
            p.output[h][static_cast<size_t>(row) * width + col] = value;
        }
    }
    sync.sync();
}

struct ED3DGSMergeParams {
    const float* base[kHeads];
    const float* delta_c[kHeads];
    const float* delta_f[kHeads];
    float* output[kHeads];
    int rows;
};

// Coalesced residual sum + activation merge kernel for ed3dgs_fused_v8_split.
// Processes pts/scales/rot/opacity per-row and SH (48 floats/row) as coalesced float4 vectors.
__device__ __forceinline__ void ed3dgs_residual_activate_block_device(
    const ED3DGSMergeParams& p,
    int block_row_begin,
    int tid,
    int block_threads) {
    const int row = block_row_begin + tid;
    if (row < p.rows) {
        const size_t r = static_cast<size_t>(row);
        // Head 0: pts [N, 3]
        const size_t off3 = r * 3;
        p.output[0][off3 + 0] = p.base[0][off3 + 0] + p.delta_c[0][off3 + 0] + p.delta_f[0][off3 + 0];
        p.output[0][off3 + 1] = p.base[0][off3 + 1] + p.delta_c[0][off3 + 1] + p.delta_f[0][off3 + 1];
        p.output[0][off3 + 2] = p.base[0][off3 + 2] + p.delta_c[0][off3 + 2] + p.delta_f[0][off3 + 2];

        // Head 1: scales [N, 3] with exp()
        p.output[1][off3 + 0] = expf(p.base[1][off3 + 0] + p.delta_c[1][off3 + 0] + p.delta_f[1][off3 + 0]);
        p.output[1][off3 + 1] = expf(p.base[1][off3 + 1] + p.delta_c[1][off3 + 1] + p.delta_f[1][off3 + 1]);
        p.output[1][off3 + 2] = expf(p.base[1][off3 + 2] + p.delta_c[1][off3 + 2] + p.delta_f[1][off3 + 2]);

        // Head 2: rotations [N, 4] with L2 normalize
        const float4 br = reinterpret_cast<const float4*>(p.base[2])[r];
        const float4 cr = reinterpret_cast<const float4*>(p.delta_c[2])[r];
        const float4 fr = reinterpret_cast<const float4*>(p.delta_f[2])[r];
        const float q0 = br.x + cr.x + fr.x;
        const float q1 = br.y + cr.y + fr.y;
        const float q2 = br.z + cr.z + fr.z;
        const float q3 = br.w + cr.w + fr.w;
        const float inv_norm = 1.0f / fmaxf(sqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3), 1e-12f);
        reinterpret_cast<float4*>(p.output[2])[r] =
            make_float4(q0 * inv_norm, q1 * inv_norm, q2 * inv_norm, q3 * inv_norm);

        // Head 3: opacity [N, 1] with sigmoid()
        const float op = p.base[3][r] + p.delta_c[3][r] + p.delta_f[3][r];
        p.output[3][r] = 1.0f / (1.0f + expf(-op));
    }

    // Head 4: SH [N, 48] = 12 float4s per Gaussian, processed fully coalesced across block threads.
    const int block_rows = min(block_threads, p.rows - block_row_begin);
    if (block_rows > 0) {
        const size_t base_vec = static_cast<size_t>(block_row_begin) * 12;
        const int total_vecs = block_rows * 12;
        const float4* b_sh = reinterpret_cast<const float4*>(p.base[4]) + base_vec;
        const float4* c_sh = reinterpret_cast<const float4*>(p.delta_c[4]) + base_vec;
        const float4* f_sh = reinterpret_cast<const float4*>(p.delta_f[4]) + base_vec;
        float4* o_sh = reinterpret_cast<float4*>(p.output[4]) + base_vec;
        for (int idx = tid; idx < total_vecs; idx += block_threads) {
            const float4 bv = b_sh[idx];
            const float4 cv = c_sh[idx];
            const float4 fv = f_sh[idx];
            o_sh[idx] = make_float4(bv.x + cv.x + fv.x, bv.y + cv.y + fv.y, bv.z + cv.z + fv.z, bv.w + cv.w + fv.w);
        }
    }
}

struct Ed3dgsDualV8Params {
    const float* base[kHeads];
    float* output[kHeads];
    const float* embeddings;         // [N, 32] FP32
    const float* backbone_w_f32;     // [2, 32, 128] FP32
    const void* backbone_w_lowp;     // [2, 128, 32] FP16 or BF16
    const float* frame_bias;         // [2, 128] FP32
    const half* first_weights;       // [2, 5, 128, 128] FP16
    const float* first_biases;       // [2, 5, 128] FP32
    const half* packed_tail_weights; // [2, 112, 128] FP16
    const float* tail_biases;        // [2, 59] FP32
    float* cta_scratch;              // [allocated_ctas, TileRows, 64] FP32
    int rows;
};

// Single-tile dual-branch E-D3DGS device kernel reusing a single DeformScratchV8
// (34.8 KB at M=64) across Coarse and Fine passes. Coarse 59-d FP32 residuals are
// staged in Per-CTA private L2 scratch; Fine fuses residual sum and activations in-place.
// Ends with worker_sync.sync() for all valid tiles.
template <int TileRows,
          gsplat_v8::BackbonePrecision Prec,
          int DeformWarps = 4,
          gsplat_v8::DeformCoopMode CoopMode = gsplat_v8::DeformCoopMode::kRowSplit,
          typename SyncPolicy>
__device__ __forceinline__ void ed3dgs_dual_v8_tile_device(
    const Ed3dgsDualV8Params& p,
    gsplat_v8::DeformScratchV8<TileRows, TileRows>& s,
    int tile_idx,
    int cta_id,
    int tid,
    const SyncPolicy& worker_sync) {
    const int tile_row_begin = tile_idx * TileRows;
    if (tile_row_begin >= p.rows) return;

    float* my_scratch = p.cta_scratch +
        static_cast<size_t>(cta_id) * TileRows * gsplat_v8::kDeformDualScratchStride;

    // Pass 1 (Coarse): compute branch 0 and store 59-d FP32 residuals into my_scratch.
    {
        gsplat_v8::DeformMlpV8Params bp{};
        bp.features = p.embeddings;
        bp.backbone_weight_f32 = p.backbone_w_f32;
        bp.backbone_weight_lowp = p.backbone_w_lowp;
        bp.backbone_bias = p.frame_bias;
        bp.rows = p.rows;
        if constexpr (Prec == gsplat_v8::BackbonePrecision::kFp32) {
            gsplat_v8::deform_backbone_fp32_chunk<true, TileRows, DeformWarps>(
                bp, s.stage.features_f32, s.activated, tile_row_begin, tid, worker_sync);
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            gsplat_v8::deform_backbone_lowp_chunk<Prec, TileRows, DeformWarps, CoopMode>(
                bp, s.stage, s.activated, tile_row_begin, tid, worker_sync);
#endif
        }
        worker_sync.sync();

#pragma unroll 1
        for (int head = 0; head < gsplat_v8::kActiveHeads; ++head) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            gsplat_v8::deform_head_linear_relu_reused_v8<TileRows, DeformWarps, CoopMode>(
                p.first_weights, p.first_biases, s.activated, s.stage.hidden, head, tid);
            worker_sync.sync();
            gsplat_v8::deform_tail_direct_reused_v8<
                TileRows, DeformWarps, CoopMode, gsplat_v8::DeformTailEpilogue::kLocalScratchOut>(
                p.packed_tail_weights, p.tail_biases, nullptr, p.rows,
                s.stage.hidden, head, tile_row_begin, tid, nullptr, my_scratch);
            worker_sync.sync();
#endif
        }
    }

    // Pass 2 (Fine): reuse s to compute branch 1, fuse Coarse residuals + base_* + activations.
    {
        gsplat_v8::DeformMlpV8Params bp{};
        bp.features = p.embeddings;
        bp.backbone_weight_f32 = p.backbone_w_f32 + 32 * kWidth;
        bp.backbone_weight_lowp =
            reinterpret_cast<const char*>(p.backbone_w_lowp) + static_cast<size_t>(kWidth) * 32 * 2;
        bp.backbone_bias = p.frame_bias + kWidth;
        bp.rows = p.rows;
        if constexpr (Prec == gsplat_v8::BackbonePrecision::kFp32) {
            gsplat_v8::deform_backbone_fp32_chunk<true, TileRows, DeformWarps>(
                bp, s.stage.features_f32, s.activated, tile_row_begin, tid, worker_sync);
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            gsplat_v8::deform_backbone_lowp_chunk<Prec, TileRows, DeformWarps, CoopMode>(
                bp, s.stage, s.activated, tile_row_begin, tid, worker_sync);
#endif
        }
        worker_sync.sync();

        const half* fine_first_w = p.first_weights + kHeads * kWidth * kWidth;
        const float* fine_first_b = p.first_biases + kHeads * kWidth;
        const half* fine_tail_w = p.packed_tail_weights + 112 * kWidth;
        const float* fine_tail_b = p.tail_biases + 59;

#pragma unroll 1
        for (int head = 0; head < gsplat_v8::kActiveHeads; ++head) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            gsplat_v8::deform_head_linear_relu_reused_v8<TileRows, DeformWarps, CoopMode>(
                fine_first_w, fine_first_b, s.activated, s.stage.hidden, head, tid);
            worker_sync.sync();
            gsplat_v8::deform_tail_direct_reused_v8<
                TileRows, DeformWarps, CoopMode, gsplat_v8::DeformTailEpilogue::kResidualActivate>(
                fine_tail_w, fine_tail_b, p.output[head], p.rows,
                s.stage.hidden, head, tile_row_begin, tid, p.base[head], my_scratch);
            worker_sync.sync();
#endif
        }
    }
}

// Persistent Solo/Tail loop shared by standalone evaluation and Colocation tail kernels.
// Uses subgroup-uniform cursor claiming so all warps exit together without barrier deadlock.
template <int TileRows,
          gsplat_v8::BackbonePrecision Prec,
          int DeformWarps = 4,
          gsplat_v8::DeformCoopMode CoopMode = gsplat_v8::DeformCoopMode::kRowSplit,
          typename SyncPolicy>
__device__ __forceinline__ void ed3dgs_dual_v8_persistent_solo_device(
    const Ed3dgsDualV8Params& p,
    gsplat_v8::DeformScratchV8<TileRows, TileRows>& scratch,
    int& shared_tile,
    int* cursor_ptr,
    int* done_tiles_ptr,
    int cta_id,
    int tid,
    const SyncPolicy& sync) {
    const int deform_tiles = (p.rows + TileRows - 1) / TileRows;
    while (true) {
        const int tile = gsplat_coloc::claim_solo_cursor_tile(
            cursor_ptr, deform_tiles, shared_tile, tid, sync);
        if (tile >= deform_tiles) {
            break;
        }
        ed3dgs_dual_v8_tile_device<TileRows, Prec, DeformWarps, CoopMode>(
            p, scratch, tile, cta_id, tid, sync);
        if (done_tiles_ptr && tid == 0) {
            atomicAdd(done_tiles_ptr, 1);
        }
    }
}

}  // namespace gsplat_ed3dgs
