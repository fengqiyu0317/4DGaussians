// Fusion-Ready Deformable-3D-Gaussians (Blender D8/W256) Deform device primitives.
//
// Structure:
// - D3DGSPrefixParams / D3DGSPrefixScratch: decoupled FP32 timenet(13->256->30) + coalesced
//   10-frequency sincosf positional encoding packing into [N, 96] FP16 features.
// - D3DGSUpstreamParams / D3DGSUpstreamScratch<TileRows>: faithful reproduction of the upstream
//   MlpScratch + WmmaTrunkThreads + WmmaHeads architecture generalized over TileRows in {16,32,64}
//   and Threads in {128,256}.
// - All device functions obey fusion_contract.cuh (explicit SyncPolicy named barrier, zero
//   __syncthreads()) for forward compatibility with multi-subgroup Colocation shells.
//
// Usage:
//   #include "fusion_contract.cuh"
//   #include "deform_d3dgs_device.cuh"
//   gsplat_d3dgs::d3dgs_upstream_tile_device<32, 256>(
//       params, scratch, tile_idx * 32, tid, gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, 256>{});

#pragma once

#include <cuda_fp16.h>
#include <mma.h>
#include <stddef.h>
#include <type_traits>

#include "fusion_contract.cuh"

namespace gsplat_d3dgs {

constexpr int kWidth = 256;
constexpr int kDepth = 8;
constexpr int kSkipLayer = 4;
constexpr int kInputDim = 93;
constexpr int kFeaturePadDim = 96;
constexpr int kHeads = 10;
constexpr int kXyzMultires = 10;
constexpr int kTMultires = 6;
constexpr int kTimeInputDim = 13;
constexpr int kTimeOutDim = 30;
constexpr int kPrefixTileRows = 32;
constexpr int kPrefixThreads = 256;

__device__ __forceinline__ float relu_f32(float x) {
    return x < 0.0f ? 0.0f : x;
}

// ---------------------------------------------------------------------------
// Part 1: Decoupled Prefix (timenet + 10-freq Sin/Cos PE -> [N, 96] FP16)
// ---------------------------------------------------------------------------

struct D3DGSTimenetParams {
    const float* timestamp;   // [1] FP32
    const float* w0;          // [256, 13] FP32
    const float* b0;          // [256] FP32
    const float* w1;          // [30, 256] FP32
    const float* b1;          // [30] FP32
    float* t_emb_out;         // [30] FP32
};

struct __align__(32) D3DGSTimenetScratch {
    float t_pe[kTimeInputDim];
    float hidden[kWidth];
};

template <typename SyncPolicy>
__device__ __forceinline__ void d3dgs_timenet_block_device(
    const D3DGSTimenetParams& p,
    D3DGSTimenetScratch& s,
    int tid,
    const SyncPolicy& sync) {
    if (tid == 0) {
        const float t = p.timestamp[0];
        s.t_pe[0] = t;
#pragma unroll
        for (int f = 0; f < kTMultires; ++f) {
            const float angle = ldexpf(t, f);
            float sv, cv;
            sincosf(angle, &sv, &cv);
            s.t_pe[1 + 2 * f] = sv;
            s.t_pe[2 + 2 * f] = cv;
        }
    }
    sync.sync();

    if (tid < kWidth) {
        float acc = p.b0[tid];
        const float* row_w0 = p.w0 + tid * kTimeInputDim;
#pragma unroll
        for (int k = 0; k < kTimeInputDim; ++k) {
            acc = fmaf(s.t_pe[k], row_w0[k], acc);
        }
        s.hidden[tid] = relu_f32(acc);
    }
    sync.sync();

    if (tid < kTimeOutDim) {
        float acc = p.b1[tid];
        const float* row_w1 = p.w1 + tid * kWidth;
#pragma unroll 4
        for (int k = 0; k < kWidth; ++k) {
            acc = fmaf(s.hidden[k], row_w1[k], acc);
        }
        p.t_emb_out[tid] = acc;
    }
    sync.sync();
}

struct D3DGSPEPackParams {
    const float* xyz;       // [N, 3] FP32
    const float* t_emb;     // [30] FP32
    half* features_out;     // [N, 96] FP16
    int rows;
};

struct __align__(32) D3DGSPrefixScratch {
    float xyz_smem[kPrefixTileRows * 3];
    half t_emb_half[32];
    alignas(16) half out_smem[kPrefixTileRows * kFeaturePadDim];
};

template <typename SyncPolicy>
__device__ __forceinline__ void d3dgs_pe_pack_tile_device(
    const D3DGSPEPackParams& p,
    D3DGSPrefixScratch& s,
    int tile_row_begin,
    int tid,
    const SyncPolicy& sync) {
    const int valid_rows = min(kPrefixTileRows, p.rows - tile_row_begin);
    if (valid_rows <= 0) {
        return;
    }

    if (tid < kPrefixTileRows * 3) {
        const int r = tid / 3;
        const int ax = tid % 3;
        const float val = (r < valid_rows)
            ? p.xyz[static_cast<size_t>(tile_row_begin + r) * 3 + ax]
            : 0.0f;
        s.xyz_smem[tid] = val;
        s.out_smem[r * kFeaturePadDim + ax] = __float2half_rn(val);
    }
    if (tid < kTimeOutDim) {
        s.t_emb_half[tid] = __float2half_rn(p.t_emb[tid]);
    }
    sync.sync();

    // Compute 32 * 10 * 3 = 960 (sin, cos) pairs using single-range-reduction sincosf.
    for (int idx = tid; idx < kPrefixTileRows * kXyzMultires * 3; idx += kPrefixThreads) {
        const int r = idx / (kXyzMultires * 3);
        const int rem = idx % (kXyzMultires * 3);
        const int f = rem / 3;
        const int ax = rem % 3;
        const float angle = ldexpf(s.xyz_smem[r * 3 + ax], f);
        float sv, cv;
        sincosf(angle, &sv, &cv);
        const int col_base = 3 + f * 6;
        s.out_smem[r * kFeaturePadDim + col_base + ax] = __float2half_rn(sv);
        s.out_smem[r * kFeaturePadDim + col_base + 3 + ax] = __float2half_rn(cv);
    }

    // Fill 30-dim timenet embedding + 3 zero-pad columns.
    const half zero_h = __float2half_rn(0.0f);
    for (int idx = tid; idx < kPrefixTileRows * (kFeaturePadDim - 63); idx += kPrefixThreads) {
        const int r = idx / (kFeaturePadDim - 63);
        const int c = idx % (kFeaturePadDim - 63);
        s.out_smem[r * kFeaturePadDim + 63 + c] = (c < kTimeOutDim) ? s.t_emb_half[c] : zero_h;
    }
    sync.sync();

    // Coalesced 16-byte vectorized global store (96 halves = 12 uint4 per row).
    const int total_vecs = valid_rows * (kFeaturePadDim / 8);
    const uint4* src = reinterpret_cast<const uint4*>(s.out_smem);
    uint4* dst = reinterpret_cast<uint4*>(
        p.features_out + static_cast<size_t>(tile_row_begin) * kFeaturePadDim);
    for (int idx = tid; idx < total_vecs; idx += kPrefixThreads) {
        dst[idx] = src[idx];
    }
    sync.sync();
}

// ---------------------------------------------------------------------------
// Part 2: Upstream D8/W256 Fused MLP (MlpScratch + WmmaTrunkThreads + WmmaHeads)
// ---------------------------------------------------------------------------

struct D3DGSUpstreamParams {
    const half* features;      // [N, 96] FP16
    const half* half_weights;  // Packed trunk (2*96*256 + 7*256*256) + head (16*256) FP16
    const float* biases;       // [8*256 + 10] FP32
    float* d_xyz;              // [N, 3] FP32
    float* d_rot;              // [N, 4] FP32
    float* d_scale;            // [N, 3] FP32
    int rows;
};

template <int TileRows>
struct __align__(32) D3DGSUpstreamScratch {
    static_assert(TileRows >= 16 && (TileRows % 16 == 0),
                  "TileRows must be a positive multiple of 16");
    static constexpr int kPaddedInput = kFeaturePadDim;                  // 96
    static constexpr int kActivationStride = kPaddedInput + kWidth + 8;  // 360
    static constexpr int kHiddenStride = kWidth + 8;                     // 264

    alignas(32) float hidden[TileRows * kHiddenStride];
    float heads[TileRows * kHeads];
    alignas(32) half activated[TileRows * kActivationStride];
};

template <int TileRows, int Threads, typename SyncPolicy>
__device__ __forceinline__ void d3dgs_upstream_tile_device(
    const D3DGSUpstreamParams& p,
    D3DGSUpstreamScratch<TileRows>& s,
    int tile_row_begin,
    int tid,
    const SyncPolicy& sync) {
    static_assert(Threads == 128 || Threads == 256, "Upstream WMMA supports 4 or 8 warps");
    namespace wmma = nvcuda::wmma;

    constexpr int kPadded = D3DGSUpstreamScratch<TileRows>::kPaddedInput;
    constexpr int kActStride = D3DGSUpstreamScratch<TileRows>::kActivationStride;
    constexpr int kHidStride = D3DGSUpstreamScratch<TileRows>::kHiddenStride;
    constexpr int kWarps = Threads / 32;
    constexpr int kWarpColumns = kWarps * 16;

    const half zero_h = __float2half_rn(0.0f);
    for (int e = tid; e < TileRows * kPadded; e += Threads) {
        const int r = e / kPadded;
        const int c = e % kPadded;
        const int row = tile_row_begin + r;
        s.activated[r * kActStride + c] =
            (row < p.rows) ? p.features[static_cast<size_t>(row) * kPadded + c] : zero_h;
    }
    sync.sync();

    const half* weight = p.half_weights;
    const int warp = tid >> 5;

#pragma unroll 1
    for (int layer = 0; layer < kDepth; ++layer) {
        const int columns = (layer == 0) ? kPadded : ((layer == 5) ? (kPadded + kWidth) : kWidth);
        const int offset = (layer == 0 || layer == 5) ? 0 : kPadded;

#pragma unroll 1
        for (int group = 0; group < 128 / kWarpColumns; ++group) {
            const int column = warp * 16 + group * kWarpColumns;
#pragma unroll 1
            for (int row = 0; row < TileRows; row += 16) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
                wmma::fill_fragment(acc0, 0.0f);
                wmma::fill_fragment(acc1, 0.0f);
#pragma unroll 1
                for (int k = 0; k < columns; k += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
                    wmma::load_matrix_sync(a, s.activated + row * kActStride + offset + k, kActStride);
                    wmma::load_matrix_sync(b0, weight + column * columns + k, columns);
                    wmma::load_matrix_sync(b1, weight + (column + 128) * columns + k, columns);
                    wmma::mma_sync(acc0, a, b0, acc0);
                    wmma::mma_sync(acc1, a, b1, acc1);
                }
                wmma::store_matrix_sync(
                    s.hidden + row * kHidStride + column, acc0, kHidStride, wmma::mem_row_major);
                wmma::store_matrix_sync(
                    s.hidden + row * kHidStride + column + 128, acc1, kHidStride, wmma::mem_row_major);
            }
        }
        sync.sync();

        for (int e = tid; e < TileRows * kWidth; e += Threads) {
            const int r = e / kWidth;
            const int col = e % kWidth;
            const float val = relu_f32(s.hidden[r * kHidStride + col] + p.biases[layer * kWidth + col]);
            s.activated[r * kActStride + kPadded + col] = __float2half_rn(val);
        }
        sync.sync();
        weight += columns * kWidth;
    }

    // 10-dim concatenated head padded to one 16-column WMMA tile.
    for (int chunk = warp; chunk < TileRows / 16; chunk += kWarps) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll 1
        for (int k = 0; k < kWidth; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
            wmma::load_matrix_sync(
                a, s.activated + chunk * 16 * kActStride + kPadded + k, kActStride);
            wmma::load_matrix_sync(b, weight + k, kWidth);
            wmma::mma_sync(acc, a, b, acc);
        }
        wmma::store_matrix_sync(
            s.hidden + chunk * 16 * kHidStride, acc, kHidStride, wmma::mem_row_major);
    }
    sync.sync();

    for (int job = tid; job < TileRows * kHeads; job += Threads) {
        const int r = job / kHeads;
        const int head = job % kHeads;
        const int row = tile_row_begin + r;
        if (row < p.rows) {
            const float value = s.hidden[r * kHidStride + head] + p.biases[kDepth * kWidth + head];
            if (head < 3) {
                p.d_xyz[static_cast<size_t>(row) * 3 + head] = value;
            } else if (head < 7) {
                p.d_rot[static_cast<size_t>(row) * 4 + (head - 3)] = value;
            } else {
                p.d_scale[static_cast<size_t>(row) * 3 + (head - 7)] = value;
            }
        }
    }
    sync.sync();
}


// ---------------------------------------------------------------------------
// Part 3: Compact & Segmented v8 D8/W256 Fused MLP (mma.sync + register reuse)
// ---------------------------------------------------------------------------

struct D3DGSV8Params {
    const half* features;      // [N, 96] FP16 (always needed for L0 and L5 skip@4)
    const half* act_in;        // [N, 256] FP16 (used when StartLayer > 0; nullptr otherwise)
    half* act_out;             // [N, 256] FP16 (used when EndLayer < 8; nullptr otherwise)
    const half* half_weights;  // Same packed layout as upstream: trunk (507904) + head (4096)
    const float* biases;       // [8*256 + 10] FP32
    float* d_xyz;              // [N, 3] FP32 (used when EndLayer == 8)
    float* d_rot;              // [N, 4] FP32
    float* d_scale;            // [N, 3] FP32
    int rows;
};

constexpr int kV8ActStride = kWidth + 8;            // 264 halves (528 B; +4 bank skew/row)
constexpr int kV8FeatStride = kFeaturePadDim + 8;   // 104 halves (208 B; +20 bank skew/row)

__device__ __forceinline__ size_t d3dgs_layer_weight_offset(int layer) {
    // L0: 96*256, L1..L4: 4*256*256, L5: 352*256, L6..L7: 2*256*256, Head: 16*256
    if (layer == 0) return 0;
    if (layer <= 5) {
        return static_cast<size_t>(kFeaturePadDim) * kWidth +
               static_cast<size_t>(layer - 1) * kWidth * kWidth;
    }
    if (layer <= 8) {
        return static_cast<size_t>(2 * kFeaturePadDim) * kWidth +
               static_cast<size_t>(layer - 1) * kWidth * kWidth;
    }
    return 0;
}

template <int TileRows>
struct __align__(32) D3DGSV8Scratch {
    static_assert(TileRows >= 16 && (TileRows % 16 == 0),
                  "TileRows must be a positive multiple of 16");
    // Compact ping-pong FP16 buffers only: eliminates FP32 hidden SMEM and idle skip@4 reservation.
    alignas(32) half buf[2][TileRows * kV8ActStride];
};

// Load 16 contiguous halves (32 B) per row across 4 lanes using one 64-bit load,
// then shuffle into mma.sync m16n8k16 fragment pair (lo=[0..7], hi=[8..15]).
__device__ __forceinline__ void load_16h_coalesced_pair(
    const half* row_k_ptr,
    int lane,
    unsigned int& out_lo,
    unsigned int& out_hi) {
    const int tid4 = lane & 3;
    const int grp_base = lane & ~3;
    const uint2 u = *reinterpret_cast<const uint2*>(row_k_ptr + tid4 * 4);
    const unsigned int lx = __shfl_sync(0xffffffff, u.x, grp_base + (tid4 >> 1));
    const unsigned int ly = __shfl_sync(0xffffffff, u.y, grp_base + (tid4 >> 1));
    out_lo = (tid4 & 1) ? ly : lx;
    const unsigned int hx = __shfl_sync(0xffffffff, u.x, grp_base + 2 + (tid4 >> 1));
    const unsigned int hy = __shfl_sync(0xffffffff, u.y, grp_base + 2 + (tid4 >> 1));
    out_hi = (tid4 & 1) ? hy : hx;
}

template <int TileRows, int DeformWarps, int LayerIdx>
__device__ __forceinline__ void d3dgs_v8_layer_mma(
    const D3DGSV8Params& p,
    const half* in_smem,
    half* out_smem,
    int tile_row_begin,
    int tid) {
    static_assert(DeformWarps == 4 || DeformWarps == 8, "d3dgs_v8 supports 4 or 8 warps");
    constexpr int kNumMicro = TileRows / 16;
    // 2-wide N=16 column blocking per step: 4 steps for 4D, 2 steps for 8D (kColSplit).
    constexpr int kNSteps = (kWidth / 16) / DeformWarps;
    constexpr int kInStride = (LayerIdx == 0) ? kV8FeatStride : kV8ActStride;
    constexpr int kWeightRowStride =
        (LayerIdx == 0) ? kFeaturePadDim : ((LayerIdx == 5) ? (kFeaturePadDim + kWidth) : kWidth);
    constexpr int kMainK = (LayerIdx == 0) ? kFeaturePadDim : kWidth;
    constexpr int kMainWeightColOff = (LayerIdx == 5) ? kFeaturePadDim : 0;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;        // 0..7
    const int pair = (lane & 3) * 2;    // 0, 2, 4, 6

    const half* weight = p.half_weights + d3dgs_layer_weight_offset(LayerIdx);
    const float* bias = p.biases + LayerIdx * kWidth;

    const half* a_lane = in_smem + (lane % 16) * kInStride + (lane / 16) * 8;
    const unsigned int a_base = static_cast<unsigned int>(__cvta_generic_to_shared(a_lane));

#pragma unroll 1
    for (int n = 0; n < kNSteps; ++n) {
        const int col0 = warp * (kNSteps * 16) + n * 16;
        const int col1 = col0 + 8;
        const half* b_row0 = weight + static_cast<size_t>(col0 + group) * kWeightRowStride;
        const half* b_row1 = weight + static_cast<size_t>(col1 + group) * kWeightRowStride;

        float c0_lo[kNumMicro] = {};
        float c1_lo[kNumMicro] = {};
        float c2_lo[kNumMicro] = {};
        float c3_lo[kNumMicro] = {};
        float c0_hi[kNumMicro] = {};
        float c1_hi[kNumMicro] = {};
        float c2_hi[kNumMicro] = {};
        float c3_hi[kNumMicro] = {};

        // Main GEMM pass: coalesced 64-bit B loads + 2x N-reuse of ldmatrix A + kNumMicro M-reuse of B.
#pragma unroll 1
        for (int k = 0; k < kMainK; k += 16) {
            unsigned int b0_lo, b1_lo, b0_hi, b1_hi;
            load_16h_coalesced_pair(b_row0 + kMainWeightColOff + k, lane, b0_lo, b1_lo);
            load_16h_coalesced_pair(b_row1 + kMainWeightColOff + k, lane, b0_hi, b1_hi);
#pragma unroll
            for (int m = 0; m < kNumMicro; ++m) {
                unsigned int a0, a1, a2, a3;
                const unsigned int addr =
                    a_base + static_cast<unsigned int>((m * 16 * kInStride + k) * sizeof(half));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(addr)
                             : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c0_lo[m]), "+f"(c1_lo[m]), "+f"(c2_lo[m]), "+f"(c3_lo[m])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c0_hi[m]), "+f"(c1_hi[m]), "+f"(c2_hi[m]), "+f"(c3_hi[m])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
            }
        }

        // Layer 5 skip@4: coalesced 64-bit L1-cached feature loads accumulated directly into c_lo/c_hi.
        if constexpr (LayerIdx == 5) {
            const int tid4 = lane & 3;
            const int grp_base = lane & ~3;
#pragma unroll 1
            for (int k = 0; k < kFeaturePadDim; k += 16) {
                unsigned int b0_lo, b1_lo, b0_hi, b1_hi;
                load_16h_coalesced_pair(b_row0 + k, lane, b0_lo, b1_lo);
                load_16h_coalesced_pair(b_row1 + k, lane, b0_hi, b1_hi);
#pragma unroll
                for (int m = 0; m < kNumMicro; ++m) {
                    const int r0 = tile_row_begin + m * 16 + group;
                    const int r1 = r0 + 8;
                    const uint2 u0 = (r0 < p.rows)
                        ? *reinterpret_cast<const uint2*>(
                              p.features + static_cast<size_t>(r0) * kFeaturePadDim + k + tid4 * 4)
                        : make_uint2(0u, 0u);
                    const uint2 u1 = (r1 < p.rows)
                        ? *reinterpret_cast<const uint2*>(
                              p.features + static_cast<size_t>(r1) * kFeaturePadDim + k + tid4 * 4)
                        : make_uint2(0u, 0u);
                    const unsigned int a0x = __shfl_sync(0xffffffff, u0.x, grp_base + (tid4 >> 1));
                    const unsigned int a0y = __shfl_sync(0xffffffff, u0.y, grp_base + (tid4 >> 1));
                    const unsigned int a0 = (tid4 & 1) ? a0y : a0x;
                    const unsigned int a2x = __shfl_sync(0xffffffff, u0.x, grp_base + 2 + (tid4 >> 1));
                    const unsigned int a2y = __shfl_sync(0xffffffff, u0.y, grp_base + 2 + (tid4 >> 1));
                    const unsigned int a2 = (tid4 & 1) ? a2y : a2x;

                    const unsigned int a1x = __shfl_sync(0xffffffff, u1.x, grp_base + (tid4 >> 1));
                    const unsigned int a1y = __shfl_sync(0xffffffff, u1.y, grp_base + (tid4 >> 1));
                    const unsigned int a1 = (tid4 & 1) ? a1y : a1x;
                    const unsigned int a3x = __shfl_sync(0xffffffff, u1.x, grp_base + 2 + (tid4 >> 1));
                    const unsigned int a3y = __shfl_sync(0xffffffff, u1.y, grp_base + 2 + (tid4 >> 1));
                    const unsigned int a3 = (tid4 & 1) ? a3y : a3x;

                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c0_lo[m]), "+f"(c1_lo[m]), "+f"(c2_lo[m]), "+f"(c3_lo[m])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c0_hi[m]), "+f"(c1_hi[m]), "+f"(c2_hi[m]), "+f"(c3_hi[m])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
                }
            }
        }

        // Direct register epilogue for both N=8 column strips.
        const float bias0_lo = bias[col0 + pair];
        const float bias1_lo = bias[col0 + pair + 1];
        const float bias0_hi = bias[col1 + pair];
        const float bias1_hi = bias[col1 + pair + 1];
#pragma unroll
        for (int m = 0; m < kNumMicro; ++m) {
            const int r_local = m * 16 + group;
            half* dst0 = out_smem + r_local * kV8ActStride + col0 + pair;
            *reinterpret_cast<half2*>(dst0) =
                __floats2half2_rn(relu_f32(c0_lo[m] + bias0_lo), relu_f32(c1_lo[m] + bias1_lo));
            *reinterpret_cast<half2*>(dst0 + 8 * kV8ActStride) =
                __floats2half2_rn(relu_f32(c2_lo[m] + bias0_lo), relu_f32(c3_lo[m] + bias1_lo));

            half* dst1 = out_smem + r_local * kV8ActStride + col1 + pair;
            *reinterpret_cast<half2*>(dst1) =
                __floats2half2_rn(relu_f32(c0_hi[m] + bias0_hi), relu_f32(c1_hi[m] + bias1_hi));
            *reinterpret_cast<half2*>(dst1 + 8 * kV8ActStride) =
                __floats2half2_rn(relu_f32(c2_hi[m] + bias0_hi), relu_f32(c3_hi[m] + bias1_hi));
        }
    }
}

template <int TileRows, int DeformWarps>
__device__ __forceinline__ void d3dgs_v8_head_direct(
    const D3DGSV8Params& p,
    const half* in_smem,
    int tile_row_begin,
    int tid) {
    constexpr int kNumMicro = TileRows / 16;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int pair = (lane & 3) * 2;

    const half* weight = p.half_weights + d3dgs_layer_weight_offset(kDepth);
    const float* bias = p.biases + kDepth * kWidth;

    const half* a_lane = in_smem + (lane % 16) * kV8ActStride + (lane / 16) * 8;
    const unsigned int a_base = static_cast<unsigned int>(__cvta_generic_to_shared(a_lane));

    // 2 N=8 column strips (0..7 and 8..15, where 10..15 are zero-padded) x kNumMicro row chunks.
    for (int job = warp; job < kNumMicro * 2; job += DeformWarps) {
        const int m = job >> 1;
        const int col = (job & 1) * 8;
        const half* b_row = weight + static_cast<size_t>(col + group) * kWidth;

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll 1
        for (int k = 0; k < kWidth; k += 16) {
            const unsigned int b0 = *reinterpret_cast<const unsigned int*>(b_row + k + pair);
            const unsigned int b1 = *reinterpret_cast<const unsigned int*>(b_row + k + 8 + pair);
            unsigned int a0, a1, a2, a3;
            const unsigned int addr =
                a_base + static_cast<unsigned int>((m * 16 * kV8ActStride + k) * sizeof(half));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(addr)
                         : "memory");
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        const int out_c0 = col + pair;
        const int out_c1 = out_c0 + 1;
        const int r0 = tile_row_begin + m * 16 + group;
        const int r1 = r0 + 8;

        auto store_head_val = [&](int row, int ch, float val) {
            if (row >= p.rows || ch >= kHeads) return;
            const float v = val + bias[ch];
            if (ch < 3) {
                p.d_xyz[static_cast<size_t>(row) * 3 + ch] = v;
            } else if (ch < 7) {
                p.d_rot[static_cast<size_t>(row) * 4 + (ch - 3)] = v;
            } else {
                p.d_scale[static_cast<size_t>(row) * 3 + (ch - 7)] = v;
            }
        };
        store_head_val(r0, out_c0, c0);
        store_head_val(r0, out_c1, c1);
        store_head_val(r1, out_c0, c2);
        store_head_val(r1, out_c1, c3);
    }
}

template <int TileRows, int DeformWarps, int StartLayer, int EndLayer, typename SyncPolicy>
__device__ __forceinline__ void d3dgs_v8_segment_tile_device(
    const D3DGSV8Params& p,
    D3DGSV8Scratch<TileRows>& s,
    int tile_row_begin,
    int tid,
    const SyncPolicy& sync) {
    static_assert(StartLayer >= 0 && StartLayer < EndLayer && EndLayer <= kDepth,
                  "Invalid [StartLayer, EndLayer) range");
    constexpr int kThreads = DeformWarps * 32;
    const half zero_h = __float2half_rn(0.0f);

    // Stage initial input into s.buf[0].
    if constexpr (StartLayer == 0) {
        // Load [TileRows, 96] into s.buf[0] with stride kV8FeatStride (104 halves) using uint4.
        constexpr int kVecsPerRow = kFeaturePadDim / 8;  // 12 uint4
        const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = tid; idx < TileRows * kVecsPerRow; idx += kThreads) {
            const int r = idx / kVecsPerRow;
            const int v = idx % kVecsPerRow;
            const int row = tile_row_begin + r;
            uint4 val = zero_v;
            if (row < p.rows) {
                val = reinterpret_cast<const uint4*>(
                    p.features + static_cast<size_t>(row) * kFeaturePadDim)[v];
            }
            reinterpret_cast<uint4*>(s.buf[0] + r * kV8FeatStride)[v] = val;
        }
    } else {
        // Load [TileRows, 256] intermediate activation into s.buf[0] with stride kV8ActStride (264).
        constexpr int kVecsPerRow = kWidth / 8;  // 32 uint4
        const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = tid; idx < TileRows * kVecsPerRow; idx += kThreads) {
            const int r = idx / kVecsPerRow;
            const int v = idx % kVecsPerRow;
            const int row = tile_row_begin + r;
            uint4 val = zero_v;
            if (row < p.rows) {
                val = reinterpret_cast<const uint4*>(
                    p.act_in + static_cast<size_t>(row) * kWidth)[v];
            }
            reinterpret_cast<uint4*>(s.buf[0] + r * kV8ActStride)[v] = val;
        }
    }
    sync.sync();

    int cur = 0;
    auto run_layer_if = [&](auto layer_const) {
        constexpr int L = decltype(layer_const)::value;
        if constexpr (L >= StartLayer && L < EndLayer) {
            const int nxt = cur ^ 1;
            d3dgs_v8_layer_mma<TileRows, DeformWarps, L>(p, s.buf[cur], s.buf[nxt], tile_row_begin, tid);
            sync.sync();
            cur = nxt;
        }
    };

    run_layer_if(std::integral_constant<int, 0>{});
    run_layer_if(std::integral_constant<int, 1>{});
    run_layer_if(std::integral_constant<int, 2>{});
    run_layer_if(std::integral_constant<int, 3>{});
    run_layer_if(std::integral_constant<int, 4>{});
    run_layer_if(std::integral_constant<int, 5>{});
    run_layer_if(std::integral_constant<int, 6>{});
    run_layer_if(std::integral_constant<int, 7>{});

    if constexpr (EndLayer == kDepth) {
        d3dgs_v8_head_direct<TileRows, DeformWarps>(p, s.buf[cur], tile_row_begin, tid);
    } else {
        // Store intermediate [TileRows, 256] FP16 activation coalesced via uint4.
        constexpr int kVecsPerRow = kWidth / 8;  // 32 uint4
        const int valid_rows = min(TileRows, p.rows - tile_row_begin);
        if (valid_rows > 0) {
            for (int idx = tid; idx < valid_rows * kVecsPerRow; idx += kThreads) {
                const int r = idx / kVecsPerRow;
                const int v = idx % kVecsPerRow;
                reinterpret_cast<uint4*>(
                    p.act_out + static_cast<size_t>(tile_row_begin + r) * kWidth)[v] =
                    reinterpret_cast<const uint4*>(s.buf[cur] + r * kV8ActStride)[v];
            }
        }
    }
    (void)zero_h;
    sync.sync();
}

}  // namespace gsplat_d3dgs
