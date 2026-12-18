// Fusion-Ready Deform MLP device implementation (large row-block Activation-Stationary).
//
// Structure:
// - DeformMlpV8Params: descriptor supporting FP32 and low-precision (FP16/BF16) backbone weights.
// - DeformScratchV8<TileRows, ChunkRows>: union-packed SMEM layout (activated + chunked
//   features/hidden union) designed for zero SMEM store bank conflicts and compact SMEM footprint.
// - Cooperative DeformWarps in {4, 8} sharing a single DeformScratchV8 via static named barrier:
//     * DeformWarps == 4 (128 threads): baseline 4-warp path.
//     * DeformWarps == 8 (256 threads): cooperative 8-warp path supporting compile-time
//       DeformCoopMode::kRowSplit (2x4 warp groups splitting ChunkRows in half, halving WMMA
//       accumulator registers) and DeformCoopMode::kColSplit (8 warps splitting N=128 columns
//       in Head1/Tail to preserve full TileRows/16 register-level weight reuse).
// - Precision-specific backbone routines (FP32 CUDA-core, FP16 WMMA, BF16 WMMA).
// - Direct-register-epilogue Tail projection eliminating tail SMEM round-trip and extra barriers.
// - deform_mlp_v8_tile_device<TileRows, Prec, ReuseWeights, ChunkRows, DeformWarps, CoopMode>:
//   single-tile entry point usable identically from standalone, static-paired, and persistent
//   fused kernels.
//
// Usage:
//   #include "fusion_contract.cuh"
//   #include "deform_mlp_v8_device.cuh"
//   deform_mlp_v8_tile_device<64, BackbonePrecision::kFp32, true, 64, 8, DeformCoopMode::kRowSplit>(
//       params, scratch, tile_idx, tid_in_group, NamedBarrierSync<kDeformBarId, 256>{});

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stddef.h>

namespace gsplat_v8 {

constexpr int kDeformMicroRows = 16;
// Only D-NeRF 4DGS has two 32-channel planes. E-D3DGS keeps its 32-D embedding.
// We pad the 64-wide hidden dimension to the existing 128-wide MMA layout.
#ifdef GSPLAT_DNERF_4D
constexpr int kDeformInput = 64;
#else
constexpr int kDeformInput = 32;
#endif
#ifdef GSPLAT_DNERF_GEOMETRY
constexpr int kActiveHeads = 3;
#else
constexpr int kActiveHeads = 5;
#endif
constexpr int kDeformWidth = 128;
constexpr int kDeformHeads = 5;
constexpr int kDeformThreads = 128;

// 136 halfs = 272 bytes = 68 32-bit words; 68 % 32 == 4 so consecutive rows
// skew by 4 banks, giving conflict-free half2 stores and ldmatrix.m8n8.x4 loads.
constexpr int kDeformActStride = kDeformWidth + 8;

// 40 halfs/bf16s = 80 bytes = 20 32-bit words; 8 rows span all 32 banks without conflict.
constexpr int kDeformFeatLowpStride = kDeformInput + 8;

// Per-CTA FP32 residual scratch stride (floats per local row):
// xyz [0..2], scale [4..6], rot [8..11], opacity [12], sh [16..63] (16-byte aligned).
constexpr int kDeformDualScratchStride = 64;

enum class DeformTailEpilogue : int {
    kDirectStore = 0,
    kLocalScratchOut = 1,
    kResidualActivate = 2,
};

enum class BackbonePrecision : int {
    kFp32 = 0,
    kFp16 = 1,
    kBf16 = 2,
};

enum class DeformCoopMode : int {
    kRowSplit = 0,
    kColSplit = 1,
};

struct DeformMlpV8Params {
    const float* features;             // [N, 32] FP32
    const float* backbone_weight_f32;  // [32, 128] FP32 ([in, out])
    const void* backbone_weight_lowp;  // [128, 32] FP16 or BF16 ([out, in])
    const float* backbone_bias;        // [128] FP32
    const half* first_weights;         // [5, 128, 128] FP16 ([head, out, in])
    const float* first_biases;         // [5, 128] FP32
    const half* packed_tail_weights;   // [112, 128] FP16 ([head*16+out, in])
    const float* tail_biases;          // [59] FP32
    float* outputs[kDeformHeads];      // [N, 3/3/4/1/48] FP32
    int rows;
};

template <int TileRows, int ChunkRows = TileRows>
struct __align__(32) DeformScratchV8 {
    static_assert(TileRows >= kDeformMicroRows && (TileRows % kDeformMicroRows == 0),
                  "TileRows must be a positive multiple of 16");
    static_assert(ChunkRows >= kDeformMicroRows && ChunkRows <= TileRows &&
                      (ChunkRows % kDeformMicroRows == 0) && (TileRows % ChunkRows == 0),
                  "ChunkRows must be a multiple of 16 that divides TileRows");
    half activated[TileRows * kDeformActStride];
    union StageBuffer {
        float features_f32[ChunkRows * kDeformInput];
        half features_f16[ChunkRows * kDeformFeatLowpStride];
        __nv_bfloat16 features_bf16[ChunkRows * kDeformFeatLowpStride];
        half hidden[ChunkRows * kDeformActStride];
    } stage;
};

__device__ __forceinline__ float deform_relu_v8(float value) {
    return value < 0.0f ? 0.0f : value;
}

__device__ __forceinline__ int deform_head_width(int head) {
    return head < 2 ? 3 : (head == 2 ? 4 : (head == 3 ? 1 : 48));
}

__device__ __forceinline__ int deform_head_bias_offset(int head) {
    return head == 0 ? 0 : (head == 1 ? 3 : (head == 2 ? 6 : (head == 3 ? 10 : 11)));
}

__device__ __forceinline__ int deform_head_scratch_offset(int head) {
    return head == 0 ? 0 : (head == 1 ? 4 : (head == 2 ? 8 : (head == 3 ? 12 : 16)));
}

// Store 128 per-thread FP32 values into one row of FP16 SMEM using half2 pairs
// so each warp writes 16 consecutive 32-bit words with zero bank conflicts.
__device__ __forceinline__ void store_activated_row_conflict_free(
    half* dst_row, float value, int col_tid) {
    const float partner = __shfl_xor_sync(0xffffffff, value, 1);
    if ((col_tid & 1) == 0) {
        *reinterpret_cast<half2*>(dst_row + col_tid) = __floats2half2_rn(value, partner);
    }
}

// ---- Backbone: FP32 CUDA-core path (ChunkRows rows) ----

template <bool ReuseWeights, int ChunkRows, int DeformWarps = 4, typename SyncPolicy>
__device__ __forceinline__ void deform_backbone_fp32_chunk(
    const DeformMlpV8Params& p,
    float* feat_smem,
    half* activated_out,
    int chunk_row_begin,
    int tid,
    const SyncPolicy& worker_sync) {
    static_assert(DeformWarps == 4 || DeformWarps == 8,
                  "deform_backbone_fp32_chunk supports DeformWarps in {4, 8}");
    constexpr int kThreads = DeformWarps * 32;
    constexpr int kWarpGroups = DeformWarps / 4;
    constexpr int kWgRows = ChunkRows / kWarpGroups;
    static_assert((ChunkRows % kWarpGroups) == 0 && (kWgRows % 8) == 0,
                  "ChunkRows / (DeformWarps / 4) must be a multiple of 8");

    const int rows = p.rows;
    const float* feat_src = p.features;
    for (int e = tid; e < ChunkRows * kDeformInput; e += kThreads) {
        const int r = chunk_row_begin + e / kDeformInput;
        feat_smem[e] =
            r < rows ? feat_src[static_cast<size_t>(r) * kDeformInput + (e % kDeformInput)] : 0.0f;
    }
    worker_sync.sync();

    const int col_tid = (DeformWarps == 8) ? (tid & 127) : tid;
    const int wg_row_off = (DeformWarps == 8) ? ((tid >> 7) * kWgRows) : 0;
    const float bias = p.backbone_bias[col_tid];
    const float* weights = p.backbone_weight_f32;

    if constexpr (ReuseWeights) {
        constexpr int kRowsPerWeight = 8;
#pragma unroll 1
        for (int row = 0; row < kWgRows; row += kRowsPerWeight) {
            const int r_local = wg_row_off + row;
            float sum[kRowsPerWeight] = {};
#pragma unroll 1
            for (int k = 0; k < kDeformInput; ++k) {
                const float w = weights[k * kDeformWidth + col_tid];
#pragma unroll
                for (int i = 0; i < kRowsPerWeight; ++i) {
                    sum[i] = fmaf(feat_smem[(r_local + i) * kDeformInput + k], w, sum[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < kRowsPerWeight; ++i) {
                const float val =
                    (chunk_row_begin + r_local + i < rows) ? deform_relu_v8(sum[i] + bias) : 0.0f;
                store_activated_row_conflict_free(
                    activated_out + (r_local + i) * kDeformActStride, val, col_tid);
            }
        }
    } else {
#pragma unroll 1
        for (int row = 0; row < kWgRows; ++row) {
            const int r_local = wg_row_off + row;
            float sum = 0.0f;
            if (chunk_row_begin + r_local < rows) {
#pragma unroll
                for (int k = 0; k < kDeformInput; ++k) {
                    sum = fmaf(feat_smem[r_local * kDeformInput + k],
                               weights[k * kDeformWidth + col_tid], sum);
                }
                sum = deform_relu_v8(sum + bias);
            }
            store_activated_row_conflict_free(
                activated_out + r_local * kDeformActStride, sum, col_tid);
        }
    }
}

// ---- Backbone: FP16 / BF16 WMMA Tensor Core path (ChunkRows rows) ----

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Load 16 contiguous 16-bit elements (32 B) per row across 4 lanes using one 64-bit load,
// then shuffle into mma.sync m16n8k16 B-operand fragment pair (lo=[0..7], hi=[8..15]).
__device__ __forceinline__ void load_16h_coalesced_pair(
    const void* row_k_ptr,
    int lane,
    unsigned int& out_lo,
    unsigned int& out_hi) {
    const int tid4 = lane & 3;
    const int grp_base = lane & ~3;
    const uint2 u = reinterpret_cast<const uint2*>(row_k_ptr)[tid4];
    const unsigned int lx = __shfl_sync(0xffffffff, u.x, grp_base + (tid4 >> 1));
    const unsigned int ly = __shfl_sync(0xffffffff, u.y, grp_base + (tid4 >> 1));
    out_lo = (tid4 & 1) ? ly : lx;
    const unsigned int hx = __shfl_sync(0xffffffff, u.x, grp_base + 2 + (tid4 >> 1));
    const unsigned int hy = __shfl_sync(0xffffffff, u.y, grp_base + 2 + (tid4 >> 1));
    out_hi = (tid4 & 1) ? hy : hx;
}

template <BackbonePrecision Prec, int ChunkRows, int DeformWarps = 4,
          DeformCoopMode CoopMode = DeformCoopMode::kRowSplit, typename StageT,
          typename SyncPolicy>
__device__ __forceinline__ void deform_backbone_lowp_chunk(
    const DeformMlpV8Params& p,
    StageT& stage,
    half* activated_out,
    int chunk_row_begin,
    int tid,
    const SyncPolicy& worker_sync) {
    static_assert(Prec == BackbonePrecision::kFp16 || Prec == BackbonePrecision::kBf16,
                  "WMMA backbone requires FP16 or BF16");
    static_assert(DeformWarps == 4 || DeformWarps == 8,
                  "deform_backbone_lowp_chunk supports DeformWarps in {4, 8}");
    constexpr int kThreads = DeformWarps * 32;
    constexpr bool kRowSplit8 = (DeformWarps == 8) && (CoopMode == DeformCoopMode::kRowSplit);
    constexpr bool kColSplit8 = (DeformWarps == 8) && (CoopMode == DeformCoopMode::kColSplit);
    static_assert(!kRowSplit8 || (ChunkRows >= 32 && ((ChunkRows / 2) % kDeformMicroRows == 0)),
                  "8D row-split requires ChunkRows >= 32 and ChunkRows/2 divisible by 16");
    constexpr int kWgRows = kRowSplit8 ? (ChunkRows / 2) : ChunkRows;
    constexpr int kNumMicro = kWgRows / kDeformMicroRows;
    constexpr int kNSteps = kColSplit8 ? 2 : 4;

    const int rows = p.rows;
    const float* feat_src = p.features;

    for (int pair_idx = tid; pair_idx < ChunkRows * (kDeformInput / 2);
         pair_idx += kThreads) {
        const int r = pair_idx / (kDeformInput / 2);
        const int c = (pair_idx % (kDeformInput / 2)) * 2;
        float2 v = make_float2(0.0f, 0.0f);
        if (chunk_row_begin + r < rows) {
            v = *reinterpret_cast<const float2*>(
                feat_src + static_cast<size_t>(chunk_row_begin + r) * kDeformInput + c);
        }
        if constexpr (Prec == BackbonePrecision::kFp16) {
            *reinterpret_cast<half2*>(stage.features_f16 + r * kDeformFeatLowpStride + c) =
                __floats2half2_rn(v.x, v.y);
        } else {
            *reinterpret_cast<__nv_bfloat162*>(
                stage.features_bf16 + r * kDeformFeatLowpStride + c) =
                __floats2bfloat162_rn(v.x, v.y);
        }
    }
    worker_sync.sync();

    const int warp = tid / 32;
    const int lane = tid % 32;
    const int group = lane / 4;
    const int pair = (lane % 4) * 2;
    const int wg_row_off = kRowSplit8 ? ((warp >> 2) * kWgRows) : 0;
    const int col_warp = kRowSplit8 ? (warp & 3) : warp;
    const char* smem_in = (Prec == BackbonePrecision::kFp16)
                              ? reinterpret_cast<const char*>(stage.features_f16)
                              : reinterpret_cast<const char*>(stage.features_bf16);
    const char* a_lane_base =
        smem_in + ((wg_row_off + (lane % 16)) * kDeformFeatLowpStride + (lane / 16) * 8) * 2;
    const unsigned int a_base = static_cast<unsigned int>(__cvta_generic_to_shared(a_lane_base));
    const char* w_base = reinterpret_cast<const char*>(p.backbone_weight_lowp);
    const float* bias = p.backbone_bias;

#pragma unroll 1
    for (int n = 0; n < kNSteps; ++n) {
        const int col =
            kColSplit8 ? (col_warp * 16 + n * 8) : (col_warp * 16 + (n / 2) * 64 + (n % 2) * 8);
        const char* b_row =
            w_base + static_cast<size_t>(col + group) * kDeformInput * 2;
        float c0[kNumMicro] = {};
        float c1[kNumMicro] = {};
        float c2[kNumMicro] = {};
        float c3[kNumMicro] = {};
#pragma unroll
        for (int k = 0; k < kDeformInput; k += 16) {
            unsigned int b0, b1;
            load_16h_coalesced_pair(b_row + k * 2, lane, b0, b1);
#pragma unroll
            for (int m = 0; m < kNumMicro; ++m) {
                unsigned int a0, a1, a2, a3;
                const unsigned int addr =
                    a_base +
                    static_cast<unsigned int>(
                        (m * kDeformMicroRows * kDeformFeatLowpStride + k) * 2);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(addr)
                             : "memory");
                if constexpr (Prec == BackbonePrecision::kFp16) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c0[m]), "+f"(c1[m]), "+f"(c2[m]), "+f"(c3[m])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c0[m]), "+f"(c1[m]), "+f"(c2[m]), "+f"(c3[m])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        const float b0_bias = bias[col + pair];
        const float b1_bias = bias[col + pair + 1];
#pragma unroll
        for (int m = 0; m < kNumMicro; ++m) {
            const int r_local = wg_row_off + m * kDeformMicroRows + group;
            const int r0 = chunk_row_begin + r_local;
            const int r1 = r0 + 8;
            half* dst = activated_out + r_local * kDeformActStride + col + pair;
            *reinterpret_cast<half2*>(dst) =
                (r0 < rows)
                    ? __floats2half2_rn(deform_relu_v8(c0[m] + b0_bias),
                                        deform_relu_v8(c1[m] + b1_bias))
                    : __floats2half2_rn(0.0f, 0.0f);
            *reinterpret_cast<half2*>(dst + 8 * kDeformActStride) =
                (r1 < rows)
                    ? __floats2half2_rn(deform_relu_v8(c2[m] + b0_bias),
                                        deform_relu_v8(c3[m] + b1_bias))
                    : __floats2half2_rn(0.0f, 0.0f);
        }
    }
}

// ---- Head1 + Tail: register-level weight reuse across micro-tiles ----

template <int ChunkRows, int DeformWarps = 4,
          DeformCoopMode CoopMode = DeformCoopMode::kRowSplit>
__device__ __forceinline__ void deform_head_linear_relu_reused_v8(
    const half* first_weights,
    const float* first_biases,
    const half* activated,
    half* hidden_out,
    int head,
    int tid) {
    static_assert(DeformWarps == 4 || DeformWarps == 8,
                  "deform_head_linear_relu_reused_v8 supports DeformWarps in {4, 8}");
    constexpr bool kRowSplit8 = (DeformWarps == 8) && (CoopMode == DeformCoopMode::kRowSplit);
    constexpr bool kColSplit8 = (DeformWarps == 8) && (CoopMode == DeformCoopMode::kColSplit);
    static_assert(!kRowSplit8 || (ChunkRows >= 32 && ((ChunkRows / 2) % kDeformMicroRows == 0)),
                  "8D row-split requires ChunkRows >= 32 and ChunkRows/2 divisible by 16");
    constexpr int kWgRows = kRowSplit8 ? (ChunkRows / 2) : ChunkRows;
    constexpr int kNumMicro = kWgRows / kDeformMicroRows;
    constexpr int kNSteps = kColSplit8 ? 2 : 4;

    const int warp = tid / 32;
    const int lane = tid % 32;
    const int group = lane / 4;
    const int pair = (lane % 4) * 2;
    const int wg_row_off = kRowSplit8 ? ((warp >> 2) * kWgRows) : 0;
    const int col_warp = kRowSplit8 ? (warp & 3) : warp;

    const half* weights = first_weights + head * kDeformWidth * kDeformWidth;
    const float* bias = first_biases + head * kDeformWidth;
    const half* a_lane =
        activated + (wg_row_off + (lane % 16)) * kDeformActStride + (lane / 16) * 8;
    const unsigned int a_base = static_cast<unsigned int>(__cvta_generic_to_shared(a_lane));

#pragma unroll 1
    for (int n = 0; n < kNSteps; ++n) {
        const int col =
            kColSplit8 ? (col_warp * 16 + n * 8) : (col_warp * 16 + (n / 2) * 64 + (n % 2) * 8);
        const half* b_row = weights + (col + group) * kDeformWidth;
        float c0[kNumMicro] = {};
        float c1[kNumMicro] = {};
        float c2[kNumMicro] = {};
        float c3[kNumMicro] = {};
#pragma unroll 1
        for (int k = 0; k < kDeformWidth; k += 16) {
            unsigned int b0, b1;
            load_16h_coalesced_pair(b_row + k, lane, b0, b1);
#pragma unroll
            for (int m = 0; m < kNumMicro; ++m) {
                unsigned int a0, a1, a2, a3;
                const unsigned int addr =
                    a_base +
                    static_cast<unsigned int>(
                        (m * kDeformMicroRows * kDeformActStride + k) * sizeof(half));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(addr)
                             : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c0[m]), "+f"(c1[m]), "+f"(c2[m]), "+f"(c3[m])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        const float b0_bias = bias[col + pair];
        const float b1_bias = bias[col + pair + 1];
#pragma unroll
        for (int m = 0; m < kNumMicro; ++m) {
            half* dst =
                hidden_out + (wg_row_off + m * kDeformMicroRows + group) * kDeformActStride +
                col + pair;
            *reinterpret_cast<half2*>(dst) =
                __floats2half2_rn(deform_relu_v8(c0[m] + b0_bias),
                                  deform_relu_v8(c1[m] + b1_bias));
            *reinterpret_cast<half2*>(dst + 8 * kDeformActStride) =
                __floats2half2_rn(deform_relu_v8(c2[m] + b0_bias),
                                  deform_relu_v8(c3[m] + b1_bias));
        }
    }
}

template <int ChunkRows, int DeformWarps = 4,
          DeformCoopMode CoopMode = DeformCoopMode::kRowSplit,
          DeformTailEpilogue Epilogue = DeformTailEpilogue::kDirectStore>
__device__ __forceinline__ void deform_tail_direct_reused_v8(
    const half* packed_tail_weights,
    const float* tail_biases,
    float* output,
    int rows,
    const half* hidden_in,
    int head,
    int chunk_row_begin,
    int tid,
    const float* base_head = nullptr,
    float* cta_scratch = nullptr) {
    static_assert(DeformWarps == 4 || DeformWarps == 8,
                  "deform_tail_direct_reused_v8 supports DeformWarps in {4, 8}");
    constexpr bool kRowSplit8 = (DeformWarps == 8) && (CoopMode == DeformCoopMode::kRowSplit);
    constexpr bool kColSplit8 = (DeformWarps == 8) && (CoopMode == DeformCoopMode::kColSplit);
    static_assert(!kRowSplit8 || (ChunkRows >= 32 && ((ChunkRows / 2) % kDeformMicroRows == 0)),
                  "8D row-split requires ChunkRows >= 32 and ChunkRows/2 divisible by 16");
    constexpr int kWgRows = kRowSplit8 ? (ChunkRows / 2) : ChunkRows;
    constexpr int kNumMicro = kWgRows / kDeformMicroRows;

    const int warp = tid / 32;
    const int lane = tid % 32;
    const int width = deform_head_width(head);
    const int max_cols = head == 4 ? 48 : 8;
    const int wg_row_off = kRowSplit8 ? ((warp >> 2) * kWgRows) : 0;
    const int col_warp = kRowSplit8 ? (warp & 3) : warp;
    const int warp_col = kColSplit8 ? (col_warp * 8) : (col_warp * 16);
    if (warp_col >= max_cols) return;

    const int group = lane / 4;
    const int pair = (lane % 4) * 2;
    const int bias_off = deform_head_bias_offset(head);
    const half* weights = packed_tail_weights + head * 16 * kDeformWidth;
    const half* a_lane =
        hidden_in + (wg_row_off + (lane % 16)) * kDeformActStride + (lane / 16) * 8;
    const unsigned int a_base = static_cast<unsigned int>(__cvta_generic_to_shared(a_lane));
    const int col_end = kColSplit8 ? (warp_col + 8) : min(warp_col + 16, max_cols);

#pragma unroll 1
    for (int col = warp_col; col < col_end; col += 8) {
        const half* b_row = weights + (col + group) * kDeformWidth;
        float c0[kNumMicro] = {};
        float c1[kNumMicro] = {};
        float c2[kNumMicro] = {};
        float c3[kNumMicro] = {};
#pragma unroll 1
        for (int k = 0; k < kDeformWidth; k += 16) {
            unsigned int b0, b1;
            load_16h_coalesced_pair(b_row + k, lane, b0, b1);
#pragma unroll
            for (int m = 0; m < kNumMicro; ++m) {
                unsigned int a0, a1, a2, a3;
                const unsigned int addr =
                    a_base +
                    static_cast<unsigned int>(
                        (m * kDeformMicroRows * kDeformActStride + k) * sizeof(half));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(addr)
                             : "memory");
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(c0[m]), "+f"(c1[m]), "+f"(c2[m]), "+f"(c3[m])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        const int col0 = col + pair;
        const int col1 = col0 + 1;
        if constexpr (Epilogue == DeformTailEpilogue::kDirectStore) {
            if (head == 4) {
                const float b0 = tail_biases[bias_off + col0];
                const float b1 = tail_biases[bias_off + col1];
#pragma unroll
                for (int m = 0; m < kNumMicro; ++m) {
                    const int r0 = chunk_row_begin + wg_row_off + m * kDeformMicroRows + group;
                    const int r1 = r0 + 8;
                    if (r0 < rows) {
                        *reinterpret_cast<float2*>(output + static_cast<size_t>(r0) * 48 + col0) =
                            make_float2(c0[m] + b0, c1[m] + b1);
                    }
                    if (r1 < rows) {
                        *reinterpret_cast<float2*>(output + static_cast<size_t>(r1) * 48 + col0) =
                            make_float2(c2[m] + b0, c3[m] + b1);
                    }
                }
            } else {
                if (col0 < width) {
                    const float b0 = tail_biases[bias_off + col0];
#pragma unroll
                    for (int m = 0; m < kNumMicro; ++m) {
                        const int r0 = chunk_row_begin + wg_row_off + m * kDeformMicroRows + group;
                        const int r1 = r0 + 8;
                        if (r0 < rows) output[static_cast<size_t>(r0) * width + col0] = c0[m] + b0;
                        if (r1 < rows) output[static_cast<size_t>(r1) * width + col0] = c2[m] + b0;
                    }
                }
                if (col1 < width) {
                    const float b1 = tail_biases[bias_off + col1];
#pragma unroll
                    for (int m = 0; m < kNumMicro; ++m) {
                        const int r0 = chunk_row_begin + wg_row_off + m * kDeformMicroRows + group;
                        const int r1 = r0 + 8;
                        if (r0 < rows) output[static_cast<size_t>(r0) * width + col1] = c1[m] + b1;
                        if (r1 < rows) output[static_cast<size_t>(r1) * width + col1] = c3[m] + b1;
                    }
                }
            }
        } else if constexpr (Epilogue == DeformTailEpilogue::kLocalScratchOut) {
            if (head == 4) {
                const float b0 = tail_biases[bias_off + col0];
                const float b1 = tail_biases[bias_off + col1];
#pragma unroll
                for (int m = 0; m < kNumMicro; ++m) {
                    const int r_local0 = wg_row_off + m * kDeformMicroRows + group;
                    const int r_local1 = r_local0 + 8;
                    const int r0 = chunk_row_begin + r_local0;
                    const int r1 = r0 + 8;
                    if (r0 < rows) {
                        *reinterpret_cast<float2*>(
                            cta_scratch + r_local0 * kDeformDualScratchStride + 16 + col0) =
                            make_float2(c0[m] + b0, c1[m] + b1);
                    }
                    if (r1 < rows) {
                        *reinterpret_cast<float2*>(
                            cta_scratch + r_local1 * kDeformDualScratchStride + 16 + col0) =
                            make_float2(c2[m] + b0, c3[m] + b1);
                    }
                }
            } else {
                const int scratch_off = deform_head_scratch_offset(head);
                if (col0 < width) {
                    const float b0 = tail_biases[bias_off + col0];
#pragma unroll
                    for (int m = 0; m < kNumMicro; ++m) {
                        const int r_local0 = wg_row_off + m * kDeformMicroRows + group;
                        const int r_local1 = r_local0 + 8;
                        const int r0 = chunk_row_begin + r_local0;
                        const int r1 = r0 + 8;
                        if (r0 < rows) {
                            cta_scratch[r_local0 * kDeformDualScratchStride + scratch_off + col0] =
                                c0[m] + b0;
                        }
                        if (r1 < rows) {
                            cta_scratch[r_local1 * kDeformDualScratchStride + scratch_off + col0] =
                                c2[m] + b0;
                        }
                    }
                }
                if (col1 < width) {
                    const float b1 = tail_biases[bias_off + col1];
#pragma unroll
                    for (int m = 0; m < kNumMicro; ++m) {
                        const int r_local0 = wg_row_off + m * kDeformMicroRows + group;
                        const int r_local1 = r_local0 + 8;
                        const int r0 = chunk_row_begin + r_local0;
                        const int r1 = r0 + 8;
                        if (r0 < rows) {
                            cta_scratch[r_local0 * kDeformDualScratchStride + scratch_off + col1] =
                                c1[m] + b1;
                        }
                        if (r1 < rows) {
                            cta_scratch[r_local1 * kDeformDualScratchStride + scratch_off + col1] =
                                c3[m] + b1;
                        }
                    }
                }
            }
        } else {
            if (head == 4) {
                const float b0 = tail_biases[bias_off + col0];
                const float b1 = tail_biases[bias_off + col1];
#pragma unroll
                for (int m = 0; m < kNumMicro; ++m) {
                    const int r_local0 = wg_row_off + m * kDeformMicroRows + group;
                    const int r_local1 = r_local0 + 8;
                    const int r0 = chunk_row_begin + r_local0;
                    const int r1 = r0 + 8;
                    if (r0 < rows) {
                        const float2 sc = *reinterpret_cast<const float2*>(
                            cta_scratch + r_local0 * kDeformDualScratchStride + 16 + col0);
                        const float2 bv = *reinterpret_cast<const float2*>(
                            base_head + static_cast<size_t>(r0) * 48 + col0);
                        *reinterpret_cast<float2*>(output + static_cast<size_t>(r0) * 48 + col0) =
                            make_float2((bv.x + sc.x) + (c0[m] + b0),
                                        (bv.y + sc.y) + (c1[m] + b1));
                    }
                    if (r1 < rows) {
                        const float2 sc = *reinterpret_cast<const float2*>(
                            cta_scratch + r_local1 * kDeformDualScratchStride + 16 + col0);
                        const float2 bv = *reinterpret_cast<const float2*>(
                            base_head + static_cast<size_t>(r1) * 48 + col0);
                        *reinterpret_cast<float2*>(output + static_cast<size_t>(r1) * 48 + col0) =
                            make_float2((bv.x + sc.x) + (c2[m] + b0),
                                        (bv.y + sc.y) + (c3[m] + b1));
                    }
                }
            } else if (head == 2) {
                // Warp-uniform rotation L2 normalization: (col 0,1) on lane%4==0 and
                // (col 2,3) on lane%4==1 exchange partial sums via xor-1 shuffle. All 32
                // lanes of the active warp execute the shuffle unconditionally.
                const bool valid_col = (col0 < 4);
                const float b0 = valid_col ? tail_biases[bias_off + col0] : 0.0f;
                const float b1 = valid_col ? tail_biases[bias_off + col1] : 0.0f;
#pragma unroll
                for (int m = 0; m < kNumMicro; ++m) {
                    const int r_local0 = wg_row_off + m * kDeformMicroRows + group;
                    const int r_local1 = r_local0 + 8;
                    const int r0 = chunk_row_begin + r_local0;
                    const int r1 = r0 + 8;

                    float q0 = 0.0f;
                    float q1 = 0.0f;
                    if (valid_col && r0 < rows) {
                        const float2 sc = *reinterpret_cast<const float2*>(
                            cta_scratch + r_local0 * kDeformDualScratchStride + 8 + col0);
                        const float2 bv = *reinterpret_cast<const float2*>(
                            base_head + static_cast<size_t>(r0) * 4 + col0);
                        q0 = (bv.x + sc.x) + (c0[m] + b0);
                        q1 = (bv.y + sc.y) + (c1[m] + b1);
                    }
                    const float sq0 = q0 * q0 + q1 * q1;
                    const float sum_sq0 = sq0 + __shfl_xor_sync(0xffffffff, sq0, 1);
                    if (valid_col && r0 < rows) {
                        const float inv_norm0 = 1.0f / fmaxf(sqrtf(sum_sq0), 1e-12f);
                        *reinterpret_cast<float2*>(output + static_cast<size_t>(r0) * 4 + col0) =
                            make_float2(q0 * inv_norm0, q1 * inv_norm0);
                    }

                    float p0 = 0.0f;
                    float p1 = 0.0f;
                    if (valid_col && r1 < rows) {
                        const float2 sc = *reinterpret_cast<const float2*>(
                            cta_scratch + r_local1 * kDeformDualScratchStride + 8 + col0);
                        const float2 bv = *reinterpret_cast<const float2*>(
                            base_head + static_cast<size_t>(r1) * 4 + col0);
                        p0 = (bv.x + sc.x) + (c2[m] + b0);
                        p1 = (bv.y + sc.y) + (c3[m] + b1);
                    }
                    const float sq1 = p0 * p0 + p1 * p1;
                    const float sum_sq1 = sq1 + __shfl_xor_sync(0xffffffff, sq1, 1);
                    if (valid_col && r1 < rows) {
                        const float inv_norm1 = 1.0f / fmaxf(sqrtf(sum_sq1), 1e-12f);
                        *reinterpret_cast<float2*>(output + static_cast<size_t>(r1) * 4 + col0) =
                            make_float2(p0 * inv_norm1, p1 * inv_norm1);
                    }
                }
            } else {
                const int scratch_off = deform_head_scratch_offset(head);
                auto apply_act = [head](float v) -> float {
                    if (head == 1) return expf(v);
                    if (head == 3) return 1.0f / (1.0f + expf(-v));
                    return v;
                };
                if (col0 < width) {
                    const float b0 = tail_biases[bias_off + col0];
#pragma unroll
                    for (int m = 0; m < kNumMicro; ++m) {
                        const int r_local0 = wg_row_off + m * kDeformMicroRows + group;
                        const int r_local1 = r_local0 + 8;
                        const int r0 = chunk_row_begin + r_local0;
                        const int r1 = r0 + 8;
                        if (r0 < rows) {
                            const float v =
                                (base_head[static_cast<size_t>(r0) * width + col0] +
                                 cta_scratch[r_local0 * kDeformDualScratchStride + scratch_off +
                                             col0]) +
                                (c0[m] + b0);
                            output[static_cast<size_t>(r0) * width + col0] = apply_act(v);
                        }
                        if (r1 < rows) {
                            const float v =
                                (base_head[static_cast<size_t>(r1) * width + col0] +
                                 cta_scratch[r_local1 * kDeformDualScratchStride + scratch_off +
                                             col0]) +
                                (c2[m] + b0);
                            output[static_cast<size_t>(r1) * width + col0] = apply_act(v);
                        }
                    }
                }
                if (col1 < width) {
                    const float b1 = tail_biases[bias_off + col1];
#pragma unroll
                    for (int m = 0; m < kNumMicro; ++m) {
                        const int r_local0 = wg_row_off + m * kDeformMicroRows + group;
                        const int r_local1 = r_local0 + 8;
                        const int r0 = chunk_row_begin + r_local0;
                        const int r1 = r0 + 8;
                        if (r0 < rows) {
                            const float v =
                                (base_head[static_cast<size_t>(r0) * width + col1] +
                                 cta_scratch[r_local0 * kDeformDualScratchStride + scratch_off +
                                             col1]) +
                                (c1[m] + b1);
                            output[static_cast<size_t>(r0) * width + col1] = apply_act(v);
                        }
                        if (r1 < rows) {
                            const float v =
                                (base_head[static_cast<size_t>(r1) * width + col1] +
                                 cta_scratch[r_local1 * kDeformDualScratchStride + scratch_off +
                                             col1]) +
                                (c3[m] + b1);
                            output[static_cast<size_t>(r1) * width + col1] = apply_act(v);
                        }
                    }
                }
            }
        }
    }
}
#endif

// ---- Single-tile Fusion-Ready entry point ----

template <int TileRows, BackbonePrecision Prec, bool ReuseWeights, int ChunkRows = TileRows,
          int DeformWarps = 4, DeformCoopMode CoopMode = DeformCoopMode::kRowSplit,
          typename SyncPolicy>
__device__ __forceinline__ void deform_mlp_v8_tile_device(
    const DeformMlpV8Params& p,
    DeformScratchV8<TileRows, ChunkRows>& s,
    int tile_idx,
    int tid,
    const SyncPolicy& worker_sync) {
    const int tile_row_begin = tile_idx * TileRows;
    if (tile_row_begin >= p.rows) return;

    // Backbone pass: compute all TileRows activations into s.activated in ChunkRows slices.
    if constexpr (ChunkRows == TileRows) {
        if constexpr (Prec == BackbonePrecision::kFp32) {
            deform_backbone_fp32_chunk<ReuseWeights, ChunkRows, DeformWarps>(
                p, s.stage.features_f32, s.activated, tile_row_begin, tid, worker_sync);
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            deform_backbone_lowp_chunk<Prec, ChunkRows, DeformWarps, CoopMode>(
                p, s.stage, s.activated, tile_row_begin, tid, worker_sync);
#endif
        }
        worker_sync.sync();
    } else {
#pragma unroll 1
        for (int chunk_off = 0; chunk_off < TileRows; chunk_off += ChunkRows) {
            if constexpr (Prec == BackbonePrecision::kFp32) {
                deform_backbone_fp32_chunk<ReuseWeights, ChunkRows, DeformWarps>(
                    p, s.stage.features_f32, s.activated + chunk_off * kDeformActStride,
                    tile_row_begin + chunk_off, tid, worker_sync);
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                deform_backbone_lowp_chunk<Prec, ChunkRows, DeformWarps, CoopMode>(
                    p, s.stage, s.activated + chunk_off * kDeformActStride,
                    tile_row_begin + chunk_off, tid, worker_sync);
#endif
            }
            worker_sync.sync();
        }
    }

    // Head pass: process each head across ChunkRows slices, reusing s.stage.hidden and
    // keeping per-head weights resident in L1 across slices.
#pragma unroll 1
    for (int head = 0; head < kActiveHeads; ++head) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (ChunkRows == TileRows) {
            deform_head_linear_relu_reused_v8<ChunkRows, DeformWarps, CoopMode>(
                p.first_weights, p.first_biases, s.activated, s.stage.hidden, head, tid);
            worker_sync.sync();
            deform_tail_direct_reused_v8<ChunkRows, DeformWarps, CoopMode>(
                p.packed_tail_weights, p.tail_biases, p.outputs[head], p.rows,
                s.stage.hidden, head, tile_row_begin, tid);
            worker_sync.sync();
        } else {
#pragma unroll 1
            for (int chunk_off = 0; chunk_off < TileRows; chunk_off += ChunkRows) {
                deform_head_linear_relu_reused_v8<ChunkRows, DeformWarps, CoopMode>(
                    p.first_weights, p.first_biases,
                    s.activated + chunk_off * kDeformActStride,
                    s.stage.hidden, head, tid);
                worker_sync.sync();
                deform_tail_direct_reused_v8<ChunkRows, DeformWarps, CoopMode>(
                    p.packed_tail_weights, p.tail_biases, p.outputs[head], p.rows,
                    s.stage.hidden, head, tile_row_begin + chunk_off, tid);
                worker_sync.sync();
            }
        }
#endif
    }
}

}  // namespace gsplat_v8
