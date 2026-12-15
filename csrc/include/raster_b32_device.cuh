// Fusion-Ready small-batch 3DGS rasterizer with warp-level conservative ellipse culling.
//
// Structure:
// - RasterParamsV8: device-side descriptor matching the dense single-camera RGB+D ABI.
// - RasterScratchB32<BatchSize>: compact single-buffered shared-memory staging for
//   BatchSize in {32, 64} Gaussians (1,280 B for batch=32, 2,560 B for batch=64).
// - coop_load_batch: attribute-split cooperative loader across warps.
// - conservative_ellipse_box_hit: exact convex-quadratic minimum over a warp's pixel
//   bounding box with safety margins to guarantee zero false-negative culls.
// - raster_tile_device<RasterWarps, BatchSize>: single-tile __device__ entry supporting
//   RasterWarps == 8 (8x4 compact warp blocks, P=1) and RasterWarps == 4 (8x8 compact
//   warp blocks with vertical 1x2 dual-pixel reuse, P=2), synchronized exclusively via
//   kRasterBarId (named barrier 1) without CTA-wide __syncthreads().
//
// Usage:
//   __shared__ gsplat_v8::RasterScratchB32<32> scratch;
//   gsplat_v8::raster_tile_device<8, 32>(params, scratch, tile_idx, tid_in_group);

#pragma once

#include <cstdint>

#include "fusion_contract.cuh"

namespace gsplat_v8 {

constexpr int kRasterTileSize = 16;
constexpr int kRasterTilePixels = kRasterTileSize * kRasterTileSize;

struct RasterParamsV8 {
    const float2* means;
    const float3* conics;
    const float* colors;
    const float* opacities;
    const int* offsets;
    const int* ids;
    const float* background;
    float* image;
    float* alpha;
    int* last;
    int width;
    int height;
    int tile_width;
    int tile_height;
    int intersections;
};

template <int BatchSize>
struct RasterScratchB32 {
    static_assert(BatchSize == 32 || BatchSize == 64,
                  "RasterScratchB32 supports BatchSize in {32, 64}");
    float2 xy[BatchSize];
    float4 conic_opacity[BatchSize];
    float4 rgbd[BatchSize];
};

static_assert(sizeof(RasterScratchB32<32>) == 1280, "batch=32 raster scratch must be 1280 B");
static_assert(sizeof(RasterScratchB32<64>) == 2560, "batch=64 raster scratch must be 2560 B");

// Returns false only when the Gaussian is mathematically guaranteed to have
// alpha < 1/255 everywhere inside [box_x_min, box_x_max] x [box_y_min, box_y_max].
// Degenerate/non-positive-definite conics and NaN/Inf inputs always return true.
__device__ __forceinline__ bool conservative_ellipse_box_hit(
    float2 xy, float4 conic_opacity,
    float box_x_min, float box_x_max,
    float box_y_min, float box_y_max) {
    const float opacity = conic_opacity.w;
    if (opacity < (1.f / 255.f) - 1e-6f) {
        return false;
    }
    const float a = conic_opacity.x;
    const float b = conic_opacity.y;
    const float c = conic_opacity.z;
    if (!(a > 0.f && c > 0.f && (a * c - b * b) > 0.f)) {
        return true;
    }

    // Offset range dx = xy.x - px in [lx, rx], dy = xy.y - py in [ly, ry].
    const float lx = xy.x - box_x_max;
    const float rx = xy.x - box_x_min;
    const float ly = xy.y - box_y_max;
    const float ry = xy.y - box_y_min;

    // For a positive-definite quadratic with global minimum at (0, 0), the minimum
    // over [lx, rx] x [ly, ry] lies on either the near vertical edge dx = ux or the
    // near horizontal edge dy = vy.
    const float ux = fminf(fmaxf(0.f, lx), rx);
    const float vy = fminf(fmaxf(0.f, ly), ry);

    const float y_opt = fminf(fmaxf(-(b * ux) / c, ly), ry);
    const float sig1 = 0.5f * (a * ux * ux + c * y_opt * y_opt) + b * ux * y_opt;

    const float x_opt = fminf(fmaxf(-(b * vy) / a, lx), rx);
    const float sig2 = 0.5f * (a * x_opt * x_opt + c * vy * vy) + b * x_opt * vy;

    const float sigma_min = fminf(sig1, sig2);
    const float tau = __logf(255.f * opacity) * 1.001f + 1e-3f;
    // For long, thin projected ellipses, positive diagonal terms of order
    // 1e5 can cancel the cross term down to a value near tau. A margin
    // proportional only to tau can then cull a pixel accepted by the FP32
    // blend. Bound the scale over the box before cancellation. Positive
    // definiteness gives 2*abs(b*dx*dy) <= a*dx*dx + c*dy*dy.
    const float xmax = fmaxf(fabsf(lx), fabsf(rx));
    const float ymax = fmaxf(fabsf(ly), fabsf(ry));
    const float scale = a * xmax * xmax + c * ymax * ymax;
    // Allow roundoff in both the edge minimum and the per-pixel evaluation.
    // The actual per-pixel test and the 1/255 threshold remain unchanged.
    const float margin = 0x1p-19f * scale;  // 16 FP32 epsilons
    return !(sigma_min > tau + margin);
}

// Attribute-split cooperative load of up to BatchSize Gaussians into shared memory.
template <int RasterWarps, int BatchSize>
__device__ __forceinline__ void coop_load_batch(
    const RasterParamsV8& p, RasterScratchB32<BatchSize>& s,
    int batch_begin, int size, int warp_id, int lane, bool aligned_rgbd) {
    if constexpr (BatchSize == 64 && RasterWarps >= 6) {
        const int attr_group = warp_id >> 1;
        const int idx = ((warp_id & 1) << 5) + lane;
        if (attr_group < 3 && idx < size) {
            const int g = p.ids[batch_begin + idx];
            if (attr_group == 0) {
                s.xy[idx] = p.means[g];
            } else if (attr_group == 1) {
                const float3 conic = p.conics[g];
                s.conic_opacity[idx] = make_float4(conic.x, conic.y, conic.z, p.opacities[g]);
            } else {
                const float* col = p.colors + g * 4;
                s.rgbd[idx] = aligned_rgbd
                                  ? *reinterpret_cast<const float4*>(col)
                                  : make_float4(col[0], col[1], col[2], col[3]);
            }
        }
    } else {
        if (warp_id < 3) {
#pragma unroll
            for (int base = 0; base < BatchSize; base += 32) {
                const int idx = base + lane;
                if (idx < size) {
                    const int g = p.ids[batch_begin + idx];
                    if (warp_id == 0) {
                        s.xy[idx] = p.means[g];
                    } else if (warp_id == 1) {
                        const float3 conic = p.conics[g];
                        s.conic_opacity[idx] =
                            make_float4(conic.x, conic.y, conic.z, p.opacities[g]);
                    } else {
                        const float* col = p.colors + g * 4;
                        s.rgbd[idx] = aligned_rgbd
                                          ? *reinterpret_cast<const float4*>(col)
                                          : make_float4(col[0], col[1], col[2], col[3]);
                    }
                }
            }
        }
    }
}

template <int RasterWarps, int BatchSize>
__device__ __forceinline__ void raster_tile_device(
    const RasterParamsV8& p, RasterScratchB32<BatchSize>& s,
    int tile, int tid_in_group) {
    static_assert(RasterWarps == 8 || RasterWarps == 4,
                  "raster_tile_device supports RasterWarps in {8, 4}");
    static_assert(BatchSize == 32 || BatchSize == 64,
                  "raster_tile_device supports BatchSize in {32, 64}");

    constexpr int kRasterThreads = RasterWarps * 32;
    using RasterSync = NamedBarrierSync<kRasterBarId, kRasterThreads>;

    const int warp_id = tid_in_group >> 5;
    const int lane = tid_in_group & 31;
    const int tiles = p.tile_width * p.tile_height;
    const int tile_row0 = (tile / p.tile_width) * kRasterTileSize;
    const int tile_col0 = (tile % p.tile_width) * kRasterTileSize;
    const int begin = p.offsets[tile];
    const int end = (tile == tiles - 1) ? p.intersections : p.offsets[tile + 1];
    const bool aligned_rgbd = (reinterpret_cast<uintptr_t>(p.colors) & 15) == 0;

    if constexpr (RasterWarps == 8) {
        // 8 warps: 2x4 grid of compact 8x4 warp blocks (P = 1 pixel/thread).
        const int warp_col_base = (warp_id & 1) * 8;
        const int warp_row_base = (warp_id >> 1) * 4;
        const int col = tile_col0 + warp_col_base + (lane & 7);
        const int row = tile_row0 + warp_row_base + (lane >> 3);

        const float px = static_cast<float>(col) + 0.5f;
        const float py = static_cast<float>(row) + 0.5f;
        const float box_x_min = static_cast<float>(tile_col0 + warp_col_base) + 0.5f;
        const float box_y_min = static_cast<float>(tile_row0 + warp_row_base) + 0.5f;

        bool done = !(row < p.height && col < p.width);
        float T = 1.f;
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        int last = 0;

        for (int batch_begin = begin; batch_begin < end; batch_begin += BatchSize) {
            if (subgroup_popc<kRasterBarId, kRasterThreads>(done) == kRasterThreads) {
                break;
            }
            const int size = min(BatchSize, end - batch_begin);
            coop_load_batch<RasterWarps, BatchSize>(
                p, s, batch_begin, size, warp_id, lane, aligned_rgbd);
            RasterSync{}.sync();

            if (!__all_sync(0xffffffffu, done)) {
#pragma unroll 1
                for (int base = 0; base < BatchSize; base += 32) {
                    const int idx = base + lane;
                    bool hit = false;
                    if (idx < size) {
                        hit = conservative_ellipse_box_hit(
                            s.xy[idx], s.conic_opacity[idx],
                            box_x_min, box_x_min + 7.f,
                            box_y_min, box_y_min + 3.f);
                    }
                    unsigned int mask = __ballot_sync(0xffffffffu, hit);
                    while (mask != 0u && !done) {
                        const int bit = __ffs(mask) - 1;
                        mask &= (mask - 1u);
                        const int t = base + bit;
                        const float4 conic = s.conic_opacity[t];
                        const float2 xy = s.xy[t];
                        const float dx = xy.x - px;
                        const float dy = xy.y - py;
                        const float sigma =
                            0.5f * (conic.x * dx * dx + conic.z * dy * dy) + conic.y * dx * dy;
                        const float alpha = min(0.999f, conic.w * __expf(-sigma));
                        if (sigma < 0.f || alpha < (1.f / 255.f)) {
                            continue;
                        }
                        const float next_T = T * (1.f - alpha);
                        if (next_T <= 1e-4f) {
                            done = true;
                            break;
                        }
                        const float vis = alpha * T;
                        const float4 rgbd = s.rgbd[t];
                        c0 += rgbd.x * vis;
                        c1 += rgbd.y * vis;
                        c2 += rgbd.z * vis;
                        c3 += rgbd.w * vis;
                        last = batch_begin + t;
                        T = next_T;
                    }
                }
            }
        }

        // Recompute pixel coordinates for writeback to keep live registers low across the loop.
        const int out_col = (tile % p.tile_width) * kRasterTileSize + (warp_id & 1) * 8 + (lane & 7);
        const int out_row = (tile / p.tile_width) * kRasterTileSize + (warp_id >> 1) * 4 + (lane >> 3);
        if (out_row < p.height && out_col < p.width) {
            const int index = out_row * p.width + out_col;
            p.alpha[index] = 1.f - T;
            p.image[index * 4 + 0] = c0 + T * p.background[0];
            p.image[index * 4 + 1] = c1 + T * p.background[1];
            p.image[index * 4 + 2] = c2 + T * p.background[2];
            p.image[index * 4 + 3] = c3 + T * p.background[3];
            p.last[index] = last;
        }
    } else {
        // 4 warps: 2x2 grid of compact 8x8 warp blocks, vertical 1x2 pixels/thread (P = 2).
        const int warp_col_base = (warp_id & 1) * 8;
        const int warp_row_base = (warp_id >> 1) * 8;
        const int col = tile_col0 + warp_col_base + (lane & 7);
        const int row0 = tile_row0 + warp_row_base + ((lane >> 3) << 1);
        const int row1 = row0 + 1;

        const float px = static_cast<float>(col) + 0.5f;
        const float py0 = static_cast<float>(row0) + 0.5f;
        const float py1 = static_cast<float>(row1) + 0.5f;
        const float box_x_min = static_cast<float>(tile_col0 + warp_col_base) + 0.5f;
        const float box_y_min = static_cast<float>(tile_row0 + warp_row_base) + 0.5f;

        bool done0 = !(row0 < p.height && col < p.width);
        bool done1 = !(row1 < p.height && col < p.width);
        float T0 = 1.f, T1 = 1.f;
        float c0_0 = 0.f, c0_1 = 0.f, c0_2 = 0.f, c0_3 = 0.f;
        float c1_0 = 0.f, c1_1 = 0.f, c1_2 = 0.f, c1_3 = 0.f;
        int last0 = 0, last1 = 0;

        for (int batch_begin = begin; batch_begin < end; batch_begin += BatchSize) {
            const bool local_done = done0 && done1;
            if (subgroup_popc<kRasterBarId, kRasterThreads>(local_done) == kRasterThreads) {
                break;
            }
            const int size = min(BatchSize, end - batch_begin);
            coop_load_batch<RasterWarps, BatchSize>(
                p, s, batch_begin, size, warp_id, lane, aligned_rgbd);
            RasterSync{}.sync();

            if (!__all_sync(0xffffffffu, local_done)) {
#pragma unroll 1
                for (int base = 0; base < BatchSize; base += 32) {
                    const int idx = base + lane;
                    bool hit = false;
                    if (idx < size) {
                        hit = conservative_ellipse_box_hit(
                            s.xy[idx], s.conic_opacity[idx],
                            box_x_min, box_x_min + 7.f,
                            box_y_min, box_y_min + 7.f);
                    }
                    unsigned int mask = __ballot_sync(0xffffffffu, hit);
                    while (mask != 0u && !(done0 && done1)) {
                        const int bit = __ffs(mask) - 1;
                        mask &= (mask - 1u);
                        const int t = base + bit;
                        const float4 conic = s.conic_opacity[t];
                        const float2 xy = s.xy[t];
                        const float dx = xy.x - px;

                        bool apply0 = false;
                        float vis0 = 0.f;
                        float next_T0 = T0;
                        if (!done0) {
                            const float dy0 = xy.y - py0;
                            const float sigma0 =
                                0.5f * (conic.x * dx * dx + conic.z * dy0 * dy0) +
                                conic.y * dx * dy0;
                            const float alpha0 = min(0.999f, conic.w * __expf(-sigma0));
                            if (sigma0 >= 0.f && alpha0 >= (1.f / 255.f)) {
                                next_T0 = T0 * (1.f - alpha0);
                                if (next_T0 <= 1e-4f) {
                                    done0 = true;
                                } else {
                                    apply0 = true;
                                    vis0 = alpha0 * T0;
                                }
                            }
                        }

                        bool apply1 = false;
                        float vis1 = 0.f;
                        float next_T1 = T1;
                        if (!done1) {
                            const float dy1 = xy.y - py1;
                            const float sigma1 =
                                0.5f * (conic.x * dx * dx + conic.z * dy1 * dy1) +
                                conic.y * dx * dy1;
                            const float alpha1 = min(0.999f, conic.w * __expf(-sigma1));
                            if (sigma1 >= 0.f && alpha1 >= (1.f / 255.f)) {
                                next_T1 = T1 * (1.f - alpha1);
                                if (next_T1 <= 1e-4f) {
                                    done1 = true;
                                } else {
                                    apply1 = true;
                                    vis1 = alpha1 * T1;
                                }
                            }
                        }

                        if (apply0 || apply1) {
                            const float4 rgbd = s.rgbd[t];
                            const int gid = batch_begin + t;
                            if (apply0) {
                                c0_0 += rgbd.x * vis0;
                                c0_1 += rgbd.y * vis0;
                                c0_2 += rgbd.z * vis0;
                                c0_3 += rgbd.w * vis0;
                                last0 = gid;
                                T0 = next_T0;
                            }
                            if (apply1) {
                                c1_0 += rgbd.x * vis1;
                                c1_1 += rgbd.y * vis1;
                                c1_2 += rgbd.z * vis1;
                                c1_3 += rgbd.w * vis1;
                                last1 = gid;
                                T1 = next_T1;
                            }
                        }
                    }
                }
            }
        }

        const int out_col = (tile % p.tile_width) * kRasterTileSize + (warp_id & 1) * 8 + (lane & 7);
        const int out_row0 =
            (tile / p.tile_width) * kRasterTileSize + (warp_id >> 1) * 8 + ((lane >> 3) << 1);
        const int out_row1 = out_row0 + 1;
        if (out_col < p.width) {
            if (out_row0 < p.height) {
                const int idx0 = out_row0 * p.width + out_col;
                p.alpha[idx0] = 1.f - T0;
                p.image[idx0 * 4 + 0] = c0_0 + T0 * p.background[0];
                p.image[idx0 * 4 + 1] = c0_1 + T0 * p.background[1];
                p.image[idx0 * 4 + 2] = c0_2 + T0 * p.background[2];
                p.image[idx0 * 4 + 3] = c0_3 + T0 * p.background[3];
                p.last[idx0] = last0;
            }
            if (out_row1 < p.height) {
                const int idx1 = out_row1 * p.width + out_col;
                p.alpha[idx1] = 1.f - T1;
                p.image[idx1 * 4 + 0] = c1_0 + T1 * p.background[0];
                p.image[idx1 * 4 + 1] = c1_1 + T1 * p.background[1];
                p.image[idx1 * 4 + 2] = c1_2 + T1 * p.background[2];
                p.image[idx1 * 4 + 3] = c1_3 + T1 * p.background[3];
                p.last[idx1] = last1;
            }
        }
    }
}

}  // namespace gsplat_v8
