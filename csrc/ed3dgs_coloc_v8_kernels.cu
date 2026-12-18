// Static and persistent CUDA launchers for E-D3DGS v8_dual + Raster v8.
//
// Structure:
// - GSPLAT_ED3DGS_STATIC selects Fig. 3 F: one CTA per raster tile, fixed
//   candidate-aware assignments and one private FP32 slot per deformation tile.
// - ed3dgs_coloc_fused_kernel: Persistent CTA kernel combining Raster (raster_b32_device.cuh)
//   and dual-branch E-D3DGS (deform_ed3dgs_device.cuh) with the 3-slot adaptive early-stop
//   protocol (coloc_persistent_shell.cuh) and strict named-barrier isolation (bar == 3).
// - ed3dgs_coloc_solo_deform_kernel: Unified Persistent Solo/Tail kernel for E-D3DGS v8_dual
//   using Per-CTA private FP32 L2 scratch and explicit min_blocks occupancy bounds.
// - ed3dgs_coloc_solo_raster_tail_kernel & ed3dgs_coloc_solo_raster_static_kernel:
//   Persistent cursor tail kernel (subgroup-uniform exit) and static 1-CTA-per-tile Solo kernel.
// - Host launcher managing per-device high-water-mark cta_scratch (allocated at
//   max(P_default, P_d_default, required_ctas) with cudaStreamIsCapturing guards).
//
// Usage:
//   Compiled via loader.load_coloc_extension("ed3dgs_coloc_v8_...").
//   Compile-time macros:
//     GSPLAT_COLOC_RASTER_WARPS      (4 / 8)
//     GSPLAT_COLOC_RASTER_BATCH_SIZE (32 / 64)
//     GSPLAT_COLOC_DEFORM_TILE_ROWS  (32 / 64)
//     GSPLAT_COLOC_DEFORM_WARPS      (4 / 8)
//     GSPLAT_COLOC_DEFORM_COOP_MODE  (0=kRowSplit, 1=kColSplit)
//     GSPLAT_COLOC_BACKBONE_PREC     (0=FP32, 1=FP16, 2=BF16)
//     GSPLAT_COLOC_MIN_BLOCKS        (3 / 4 / 5 / 6)

#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "coloc_persistent_shell.cuh"
#include "deform_ed3dgs_device.cuh"
#include "fusion_contract.cuh"
#include "raster_b32_device.cuh"
#ifdef GSPLAT_ED3DGS_STATIC
#include "static_pairing.cuh"
#endif

#ifndef GSPLAT_COLOC_RASTER_WARPS
#define GSPLAT_COLOC_RASTER_WARPS 8
#endif

#ifndef GSPLAT_COLOC_RASTER_BATCH_SIZE
#define GSPLAT_COLOC_RASTER_BATCH_SIZE 64
#endif

#ifndef GSPLAT_COLOC_DEFORM_TILE_ROWS
#define GSPLAT_COLOC_DEFORM_TILE_ROWS 64
#endif

#ifndef GSPLAT_COLOC_DEFORM_WARPS
#define GSPLAT_COLOC_DEFORM_WARPS 4
#endif

#ifndef GSPLAT_COLOC_DEFORM_COOP_MODE
#define GSPLAT_COLOC_DEFORM_COOP_MODE 0
#endif

#ifndef GSPLAT_COLOC_BACKBONE_PREC
#define GSPLAT_COLOC_BACKBONE_PREC 1
#endif

#ifndef GSPLAT_COLOC_MIN_BLOCKS
#define GSPLAT_COLOC_MIN_BLOCKS 4
#endif

#ifndef GSPLAT_COLOC_RASTER_SOLO_MIN_BLOCKS
#define GSPLAT_COLOC_RASTER_SOLO_MIN_BLOCKS (GSPLAT_COLOC_RASTER_WARPS == 8 ? 6 : 4)
#endif

#ifndef GSPLAT_COLOC_DEFORM_SOLO_MIN_BLOCKS
#define GSPLAT_COLOC_DEFORM_SOLO_MIN_BLOCKS (GSPLAT_COLOC_DEFORM_WARPS == 4 ? 6 : 4)
#endif

using torch::Tensor;

namespace {

constexpr int kRasterWarps = GSPLAT_COLOC_RASTER_WARPS;
constexpr int kRasterBatchSize = GSPLAT_COLOC_RASTER_BATCH_SIZE;
constexpr int kTileRows = GSPLAT_COLOC_DEFORM_TILE_ROWS;
constexpr int kDeformWarps = GSPLAT_COLOC_DEFORM_WARPS;
constexpr gsplat_v8::DeformCoopMode kDeformCoopMode =
    static_cast<gsplat_v8::DeformCoopMode>(GSPLAT_COLOC_DEFORM_COOP_MODE);
constexpr gsplat_v8::BackbonePrecision kBackbonePrec =
    static_cast<gsplat_v8::BackbonePrecision>(GSPLAT_COLOC_BACKBONE_PREC);

constexpr int kRasterThreads = kRasterWarps * 32;
constexpr int kDeformThreads = kDeformWarps * 32;
constexpr int kFusedThreads = kRasterThreads + kDeformThreads;
constexpr int kMinBlocks = GSPLAT_COLOC_MIN_BLOCKS;
constexpr int kRasterSoloMinBlocks = GSPLAT_COLOC_RASTER_SOLO_MIN_BLOCKS;
constexpr int kDeformSoloMinBlocks = GSPLAT_COLOC_DEFORM_SOLO_MIN_BLOCKS;

inline void check_tensor(
    const Tensor& t,
    at::ScalarType dtype,
    c10::Device device,
    at::IntArrayRef shape,
    const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == device, name, " has wrong device");
    TORCH_CHECK(t.scalar_type() == dtype && t.is_contiguous(), name, " has wrong dtype/layout");
    TORCH_CHECK(t.sizes() == shape, name, " has wrong shape");
}

gsplat_v8::RasterParamsV8 prepare_raster(
    const std::vector<Tensor>& r,
    int64_t width,
    int64_t height,
    bool fill_nan,
    std::vector<Tensor>& out) {
    TORCH_CHECK(r.size() == 7, "expected seven raster input tensors");
    TORCH_CHECK(width > 0 && height > 0 && width <= INT_MAX / 4 / height,
                "unsupported image dimensions");
    TORCH_CHECK(r[0].dim() == 3 && r[0].size(0) == 1,
                "only dense single-camera raster inputs are supported");
    const auto device = r[0].device();
    const int64_t n = r[0].size(1);
    const int tw = static_cast<int>((width + 15) / 16);
    const int th = static_cast<int>((height + 15) / 16);
    TORCH_CHECK(n <= INT_MAX && r[5].numel() <= INT_MAX, "raster size exceeds int32 ABI");

    check_tensor(r[0], at::kFloat, device, {1, n, 2}, "means2d");
    check_tensor(r[1], at::kFloat, device, {1, n, 3}, "conics");
    check_tensor(r[2], at::kFloat, device, {1, n, 4}, "colors");
    check_tensor(r[3], at::kFloat, device, {1, n}, "opacities");
    check_tensor(r[4], at::kInt, device, {1, th, tw}, "tile_offsets");
    check_tensor(r[5], at::kInt, device, {r[5].numel()}, "flatten_ids");
    check_tensor(r[6], at::kFloat, device, {1, 4}, "background");

    const auto options = r[0].options();
    Tensor img = torch::empty({1, height, width, 4}, options);
    Tensor alpha = torch::empty({1, height, width, 1}, options);
    Tensor last = torch::empty({1, height, width}, options.dtype(at::kInt));
    if (fill_nan) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        img.fill_(qnan);
        alpha.fill_(qnan);
        last.fill_(-1);
    }
    out.push_back(img);
    out.push_back(alpha);
    out.push_back(last);

    return {
        reinterpret_cast<const float2*>(r[0].data_ptr<float>()),
        reinterpret_cast<const float3*>(r[1].data_ptr<float>()),
        r[2].data_ptr<float>(),
        r[3].data_ptr<float>(),
        r[4].data_ptr<int>(),
        r[5].data_ptr<int>(),
        r[6].data_ptr<float>(),
        img.data_ptr<float>(),
        alpha.data_ptr<float>(),
        last.data_ptr<int>(),
        static_cast<int>(width),
        static_cast<int>(height),
        tw,
        th,
        static_cast<int>(r[5].numel()),
    };
}

gsplat_ed3dgs::Ed3dgsDualV8Params prepare_ed3dgs(
    const std::vector<Tensor>& d,
    c10::Device device,
    bool fill_nan,
    std::vector<Tensor>& out) {
    TORCH_CHECK(d.size() == 13, "ed3dgs_coloc_v8 expects 13 deform input tensors");
    TORCH_CHECK(d[5].is_cuda() && d[5].device() == device && d[5].dim() == 2,
                "invalid embeddings tensor");
    const int64_t n = d[5].size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX - kTileRows, "invalid Gaussian count");

    check_tensor(d[0], at::kFloat, device, {n, 3}, "base_pts");
    check_tensor(d[1], at::kFloat, device, {n, 3}, "base_scales");
    check_tensor(d[2], at::kFloat, device, {n, 4}, "base_rotations");
    check_tensor(d[3], at::kFloat, device, {n, 1}, "base_opacity");
    check_tensor(d[4], at::kFloat, device, {n, 48}, "base_sh");
    check_tensor(d[5], at::kFloat, device, {n, 32}, "embeddings");
    check_tensor(d[6], at::kFloat, device, {2, 32, 128}, "backbone_w_t_fp32");
    check_tensor(d[7], at::kHalf, device, {2, 128, 32}, "backbone_w_fp16");
    check_tensor(d[8], at::kFloat, device, {2, 128}, "frame_bias");
    check_tensor(d[9], at::kHalf, device, {2, 5, 128, 128}, "first_w_fp16");
    check_tensor(d[10], at::kFloat, device, {2, 5, 128}, "first_b");
    check_tensor(d[11], at::kHalf, device, {2, 112, 128}, "packed_tail_w_fp16");
    check_tensor(d[12], at::kFloat, device, {2, 59}, "tail_b_cat");

    gsplat_ed3dgs::Ed3dgsDualV8Params p{};
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < gsplat_v8::kActiveHeads; ++i) {
        Tensor o = at::empty_like(d[i]);
        if (fill_nan) {
            o.fill_(qnan);
        }
        out.push_back(o);
        p.base[i] = d[i].data_ptr<float>();
        p.output[i] = o.data_ptr<float>();
    }
    p.embeddings = d[5].data_ptr<float>();
    p.backbone_w_f32 = d[6].data_ptr<float>();
    p.backbone_w_lowp = d[7].data_ptr<at::Half>();
    p.frame_bias = d[8].data_ptr<float>();
    p.first_weights = reinterpret_cast<const half*>(d[9].data_ptr<at::Half>());
    p.first_biases = d[10].data_ptr<float>();
    p.packed_tail_weights = reinterpret_cast<const half*>(d[11].data_ptr<at::Half>());
    p.tail_biases = d[12].data_ptr<float>();
    p.cta_scratch = nullptr;
    p.rows = static_cast<int>(n);
    return p;
}

#ifdef GSPLAT_ED3DGS_STATIC
extern "C" __global__ __launch_bounds__(kFusedThreads, kMinBlocks)
void ed3dgs_coloc_static_kernel(
    const __grid_constant__ gsplat_v8::RasterParamsV8 raster,
    const __grid_constant__ gsplat_ed3dgs::Ed3dgsDualV8Params deform,
    unsigned long long* timing,
    int* visits) {
    __shared__ gsplat_v8::RasterScratchB32<kRasterBatchSize> raster_scratch;
    __shared__ gsplat_v8::DeformScratchV8<kTileRows, kTileRows> deform_scratch;
    __shared__ gsplat_v8::StaticDeformTasks tasks;
    const int tid = static_cast<int>(threadIdx.x);
    const int block = static_cast<int>(blockIdx.x);
    const int raster_tiles = static_cast<int>(gridDim.x);
    const int deform_tiles = (deform.rows + kTileRows - 1) / kTileRows;

    if (tid < kRasterThreads) {
        if (timing && tid == 0) timing[block * 4] = clock64();
        gsplat_v8::raster_tile_device<kRasterWarps, kRasterBatchSize>(
            raster, raster_scratch, block, tid);
        if (timing && tid == 0) timing[block * 4 + 1] = clock64();
        if (visits && tid == 0) atomicAdd(visits + block, 1);
        return;
    }

    const int d_tid = tid - kRasterThreads;
    using DeformSync =
        gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kDeformThreads>;
    if (d_tid == 0) {
        tasks = gsplat_v8::static_deform_tasks(raster, deform_tiles, block);
    }
    DeformSync{}.sync();
    const bool active = tasks.first < deform_tiles;
    if (timing && d_tid == 0) timing[block * 4 + 2] = active ? clock64() : 0ULL;
    for (int tile = tasks.first; tile < deform_tiles; tile = tasks.next(tile, raster_tiles)) {
        // The second index selects the coarse/fine workspace. The winning
        // raster CTA may have a much larger index than the last deform tile.
        gsplat_ed3dgs::ed3dgs_dual_v8_tile_device<
            kTileRows, kBackbonePrec, kDeformWarps, kDeformCoopMode>(
            deform, deform_scratch, tile, tile, d_tid, DeformSync{});
        if (visits && d_tid == 0) atomicAdd(visits + raster_tiles + tile, 1);
    }
    if (timing && d_tid == 0) timing[block * 4 + 3] = active ? clock64() : 0ULL;
}
#else
extern "C" __global__ __launch_bounds__(kFusedThreads, kMinBlocks)
void ed3dgs_coloc_fused_kernel(
    const __grid_constant__ gsplat_v8::RasterParamsV8 raster,
    const __grid_constant__ gsplat_ed3dgs::Ed3dgsDualV8Params deform,
    int* ctrl,
    int mode,
    int early_stop_mode,
    int min_stop_tiles,
    unsigned long long* timing,
    int* done_tiles) {
    __shared__ gsplat_v8::RasterScratchB32<kRasterBatchSize> raster_scratch;
    __shared__ gsplat_v8::DeformScratchV8<kTileRows, kTileRows> deform_scratch;
    __shared__ int shared_raster_tile;
    __shared__ int shared_deform_tile;

    const int tid = static_cast<int>(threadIdx.x);
    const int block = static_cast<int>(blockIdx.x);
    const int raster_tiles = raster.tile_width * raster.tile_height;
    const int deform_tiles = (deform.rows + kTileRows - 1) / kTileRows;

    if (tid < kRasterThreads) {
        const bool active = (mode != 1) && (raster_tiles > 0);
        if (timing && tid == 0) {
            timing[block * 4 + 0] = active ? clock64() : 0ULL;
            timing[block * 4 + 1] = 0ULL;
        }
        if (active) {
            using RasterSync =
                gsplat_v8::NamedBarrierSync<gsplat_v8::kRasterBarId, kRasterThreads>;
            while (true) {
                const int tile = gsplat_coloc::claim_coloc_raster_tile(
                    ctrl, raster_tiles, deform_tiles, early_stop_mode, min_stop_tiles,
                    shared_raster_tile, tid, RasterSync{});
                if (tile >= raster_tiles) {
                    break;
                }
                gsplat_v8::raster_tile_device<kRasterWarps, kRasterBatchSize>(
                    raster, raster_scratch, tile, tid);
                if (done_tiles && tid == 0) {
                    atomicAdd(&done_tiles[0], 1);
                }
                RasterSync{}.sync();
            }
        }
        if (timing && tid == 0 && active) {
            timing[block * 4 + 1] = clock64();
        }
        return;
    }

    const int d_tid = tid - kRasterThreads;
    const bool active = (mode != 0) && (deform_tiles > 0);
    if (timing && d_tid == 0) {
        timing[block * 4 + 2] = active ? clock64() : 0ULL;
        timing[block * 4 + 3] = 0ULL;
    }
    if (active) {
        using DeformSync =
            gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kDeformThreads>;
        while (true) {
            const int tile = gsplat_coloc::claim_coloc_deform_tile(
                ctrl, raster_tiles, deform_tiles, early_stop_mode, min_stop_tiles,
                shared_deform_tile, d_tid, DeformSync{});
            if (tile >= deform_tiles) {
                break;
            }
            gsplat_ed3dgs::ed3dgs_dual_v8_tile_device<
                kTileRows, kBackbonePrec, kDeformWarps, kDeformCoopMode>(
                deform, deform_scratch, tile, block, d_tid, DeformSync{});
            if (done_tiles && d_tid == 0) {
                atomicAdd(&done_tiles[1], 1);
            }
        }
    }
    if (timing && d_tid == 0 && active) {
        timing[block * 4 + 3] = clock64();
    }
}

#endif

extern "C" __global__ __launch_bounds__(kDeformThreads, kDeformSoloMinBlocks)
void ed3dgs_coloc_solo_deform_kernel(
    const __grid_constant__ gsplat_ed3dgs::Ed3dgsDualV8Params deform,
    int* cursor_ptr,
    int* done_tiles_ptr) {
    __shared__ gsplat_v8::DeformScratchV8<kTileRows, kTileRows> scratch;
    __shared__ int shared_tile;
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kDeformThreads> sync{};
    gsplat_ed3dgs::ed3dgs_dual_v8_persistent_solo_device<
        kTileRows, kBackbonePrec, kDeformWarps, kDeformCoopMode>(
        deform, scratch, shared_tile, cursor_ptr, done_tiles_ptr,
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x), sync);
}

extern "C" __global__ __launch_bounds__(kRasterThreads, kRasterSoloMinBlocks)
void ed3dgs_coloc_solo_raster_tail_kernel(
    const __grid_constant__ gsplat_v8::RasterParamsV8 raster,
    int* cursor_ptr,
    int* done_tiles_ptr) {
    __shared__ gsplat_v8::RasterScratchB32<kRasterBatchSize> scratch;
    __shared__ int shared_tile;
    using RasterSync =
        gsplat_v8::NamedBarrierSync<gsplat_v8::kRasterBarId, kRasterThreads>;
    const int tid = static_cast<int>(threadIdx.x);
    const int raster_tiles = raster.tile_width * raster.tile_height;
    while (true) {
        const int tile = gsplat_coloc::claim_solo_cursor_tile(
            cursor_ptr, raster_tiles, shared_tile, tid, RasterSync{});
        if (tile >= raster_tiles) {
            break;
        }
        gsplat_v8::raster_tile_device<kRasterWarps, kRasterBatchSize>(
            raster, scratch, tile, tid);
        if (done_tiles_ptr && tid == 0) {
            atomicAdd(done_tiles_ptr, 1);
        }
        RasterSync{}.sync();
    }
}

extern "C" __global__ __launch_bounds__(kRasterThreads, kRasterSoloMinBlocks)
void ed3dgs_coloc_solo_raster_static_kernel(
    const __grid_constant__ gsplat_v8::RasterParamsV8 raster,
    int* done_tiles_ptr) {
    __shared__ gsplat_v8::RasterScratchB32<kRasterBatchSize> scratch;
    const int tiles = raster.tile_width * raster.tile_height;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile < tiles) {
        gsplat_v8::raster_tile_device<kRasterWarps, kRasterBatchSize>(
            raster, scratch, tile, static_cast<int>(threadIdx.x));
        if (done_tiles_ptr && threadIdx.x == 0) {
            atomicAdd(done_tiles_ptr, 1);
        }
    }
}

#ifndef GSPLAT_ED3DGS_STATIC
struct DefaultGridCounts {
    int fused_p;
    int deform_p;
    int raster_p;
};

DefaultGridCounts get_default_grid_counts(c10::Device device) {
    static std::mutex mu;
    static std::unordered_map<int, DefaultGridCounts> cache;
    const int dev_idx = device.index();
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(dev_idx);
    if (it == cache.end()) {
        DefaultGridCounts g{
            gsplat_coloc::default_persistent_blocks_for(
                reinterpret_cast<const void*>(ed3dgs_coloc_fused_kernel),
                kFusedThreads, 0, dev_idx),
            gsplat_coloc::default_persistent_blocks_for(
                reinterpret_cast<const void*>(ed3dgs_coloc_solo_deform_kernel),
                kDeformThreads, 0, dev_idx),
            gsplat_coloc::default_persistent_blocks_for(
                reinterpret_cast<const void*>(ed3dgs_coloc_solo_raster_tail_kernel),
                kRasterThreads, 0, dev_idx),
        };
        it = cache.emplace(dev_idx, g).first;
    }
    return it->second;
}

#endif

gsplat_coloc::PerDeviceColocWorkspace& coloc_workspace() {
    static gsplat_coloc::PerDeviceColocWorkspace ws;
    return ws;
}

std::vector<int64_t> query_kernel_resources(const void* kernel, int threads) {
    cudaFuncAttributes a{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&a, kernel));
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, 0));
    return {
        static_cast<int64_t>(a.numRegs),
        static_cast<int64_t>(a.sharedSizeBytes),
        static_cast<int64_t>(a.localSizeBytes),
        static_cast<int64_t>(a.maxThreadsPerBlock),
        static_cast<int64_t>(active),
    };
}

}  // namespace

std::vector<Tensor> ed3dgs_coloc_v8_forward(
    const std::vector<Tensor>& raster,
    const std::vector<Tensor>& deform,
    int64_t width,
    int64_t height,
    int64_t blocks,
    int64_t mode,
    int64_t early_stop_mode,
    int64_t min_stop_tiles,
    bool profile,
    bool verify_counts) {
    TORCH_CHECK(!at::GradMode::is_enabled(), "ed3dgs_coloc_v8 is inference-only");
    TORCH_CHECK(mode >= 0 && mode <= 5, "mode must be in [0, 5]");
    TORCH_CHECK(early_stop_mode >= 0 && early_stop_mode <= 3,
                "early_stop_mode must be in [0, 3]");
    TORCH_CHECK(blocks >= 0 && blocks <= INT_MAX, "invalid block count");
    TORCH_CHECK(min_stop_tiles >= 0 && min_stop_tiles <= INT_MAX, "invalid min_stop_tiles");
    TORCH_CHECK(raster.size() == 7 && raster[0].is_cuda(), "expected seven CUDA raster tensors");

    const auto device = raster[0].device();
    c10::cuda::CUDAGuard guard(device);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();

    const bool fill_r = verify_counts && (mode != 1 && mode != 5);
    const bool fill_d = verify_counts && (mode != 0 && mode != 4);

    std::vector<Tensor> out;
    out.reserve(10);
    const auto rp = prepare_raster(raster, width, height, fill_r, out);
    auto dp = prepare_ed3dgs(deform, device, fill_d, out);

#ifdef GSPLAT_ED3DGS_STATIC
    TORCH_CHECK(blocks == 0 && mode == 2 && early_stop_mode == 0 && min_stop_tiles == 0,
                "Static E-D3DGS requires mode=2, blocks=0 and no early stop");
    const int p_fused = rp.tile_width * rp.tile_height;
    const int deform_tiles = (dp.rows + kTileRows - 1) / kTileRows;
    // The static debug ABI reports every tile, including idle-pair raster CTAs.
    const int count_entries = p_fused + deform_tiles;
#else
    const auto defaults = get_default_grid_counts(device);
    const int p_fused = (blocks > 0) ? static_cast<int>(blocks) : defaults.fused_p;
    const int p_deform = (mode == 5 && blocks > 0) ? static_cast<int>(blocks) : defaults.deform_p;
    const int p_raster = defaults.raster_p;
    const int count_entries = 2;
#endif

    const auto options = raster[0].options();
    Tensor timing_t = torch::empty({profile ? p_fused : 0, 4}, options.dtype(at::kLong));
    Tensor done_t = verify_counts
        ? torch::zeros({count_entries}, options.dtype(at::kInt))
        : torch::empty({0}, options.dtype(at::kInt));
    out.push_back(timing_t);
    out.push_back(done_t);

    int* done_ptr = verify_counts ? done_t.data_ptr<int>() : nullptr;
    unsigned long long* timing_ptr =
        profile ? reinterpret_cast<unsigned long long*>(timing_t.data_ptr<int64_t>()) : nullptr;

    auto& ws = coloc_workspace();
#ifdef GSPLAT_ED3DGS_STATIC
    dp.cta_scratch = ws.get_cta_scratch(
        device, stream, deform_tiles, deform_tiles, kTileRows,
        gsplat_v8::kDeformDualScratchStride);
    ed3dgs_coloc_static_kernel<<<p_fused, kFusedThreads, 0, stream>>>(
        rp, dp, timing_ptr, done_ptr);
#else
    const int initial_hwm = std::max(defaults.fused_p, defaults.deform_p);
    const int req_ctas = std::max(p_fused, p_deform);

    if (mode <= 2) {
        int* ctrl = ws.get_ctrl(device, stream);
        if (mode != 0) {
            dp.cta_scratch = ws.get_cta_scratch(
                device, stream, req_ctas, initial_hwm, kTileRows,
                gsplat_v8::kDeformDualScratchStride);
        }
        const int eff_early_stop = (mode == 2) ? static_cast<int>(early_stop_mode) : 0;
        C10_CUDA_CHECK(cudaMemsetAsync(ctrl, 0, gsplat_coloc::kCtrlSlots * sizeof(int), stream));
        ed3dgs_coloc_fused_kernel<<<p_fused, kFusedThreads, 0, stream>>>(
            rp, dp, ctrl, static_cast<int>(mode), eff_early_stop,
            static_cast<int>(min_stop_tiles), timing_ptr, done_ptr);
        if (eff_early_stop & gsplat_coloc::kStopRasterBit) {
            ed3dgs_coloc_solo_raster_tail_kernel<<<p_raster, kRasterThreads, 0, stream>>>(
                rp, &ctrl[gsplat_coloc::kCtrlRasterCursor], done_ptr ? &done_ptr[0] : nullptr);
        }
        if (eff_early_stop & gsplat_coloc::kStopDeformBit) {
            ed3dgs_coloc_solo_deform_kernel<<<p_deform, kDeformThreads, 0, stream>>>(
                dp, &ctrl[gsplat_coloc::kCtrlDeformCursor], done_ptr ? &done_ptr[1] : nullptr);
        }
    } else {
        TORCH_CHECK(!profile, "subgroup profiling requires a colocation mode (0/1/2)");
        if (mode != 5) {
            const int raster_tiles = rp.tile_width * rp.tile_height;
            ed3dgs_coloc_solo_raster_static_kernel<<<raster_tiles, kRasterThreads, 0, stream>>>(
                rp, done_ptr ? &done_ptr[0] : nullptr);
        }
        if (mode != 4 && dp.rows > 0) {
            int* ctrl = ws.get_ctrl(device, stream);
            dp.cta_scratch = ws.get_cta_scratch(
                device, stream, p_deform, initial_hwm, kTileRows,
                gsplat_v8::kDeformDualScratchStride);
            C10_CUDA_CHECK(cudaMemsetAsync(ctrl, 0, gsplat_coloc::kCtrlSlots * sizeof(int), stream));
            ed3dgs_coloc_solo_deform_kernel<<<p_deform, kDeformThreads, 0, stream>>>(
                dp, &ctrl[gsplat_coloc::kCtrlDeformCursor], done_ptr ? &done_ptr[1] : nullptr);
        }
    }
#endif
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<int64_t> ed3dgs_coloc_v8_resources() {
    return query_kernel_resources(
#ifdef GSPLAT_ED3DGS_STATIC
        reinterpret_cast<const void*>(ed3dgs_coloc_static_kernel), kFusedThreads);
#else
        reinterpret_cast<const void*>(ed3dgs_coloc_fused_kernel), kFusedThreads);
#endif
}

std::vector<std::vector<int64_t>> ed3dgs_coloc_v8_standalone_resources() {
    return {
        query_kernel_resources(
            reinterpret_cast<const void*>(ed3dgs_coloc_solo_raster_static_kernel),
            kRasterThreads),
        query_kernel_resources(
            reinterpret_cast<const void*>(ed3dgs_coloc_solo_deform_kernel),
            kDeformThreads),
        query_kernel_resources(
            reinterpret_cast<const void*>(ed3dgs_coloc_solo_raster_tail_kernel),
            kRasterThreads),
    };
}
