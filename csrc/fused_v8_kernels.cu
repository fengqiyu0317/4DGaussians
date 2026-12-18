// Standalone and fused CUDA kernel launchers for gsplat_v8 variants.
//
// Structure:
// - Thin __global__ wrappers delegating to Fusion-Ready __device__ tile functions
//   for Deform MLP (deform_mlp_v8_device.cuh) and small-batch Raster
//   (raster_b32_device.cuh) with independent Scratch structs and named barriers.
// - Two compile-time fused scheduling modes (GSPLAT_V8_FUSED_SCHED_MODE):
//     0 = Static paired (candidate-aware mapping for both deform_tiles < raster_tiles
//         and deform_tiles > raster_tiles)
//     1 = Persistent resident CTAs with independent cache-line-separated atomicAdd
//         cursors for Raster and Deform subgroups (asynchronously zeroed per launch).
// - Launcher-side caching of transposed FP16/BF16 backbone weights so timed loops
//   do not measure host-triggered weight conversion overhead.
// - Resource inspection helpers matching the bench.py contract.
//
// Usage:
//   Compiled via loader.py with compile-time macros:
//     GSPLAT_V8_DEFORM_TILE_ROWS  (16/32/64)
//     GSPLAT_V8_BACKBONE_PREC     (0=FP32, 1=FP16, 2=BF16)
//     GSPLAT_V8_REUSE_WEIGHTS     (0/1)
//     GSPLAT_V8_RASTER_WARPS      (8/4)
//     GSPLAT_V8_RASTER_BATCH_SIZE (32/64)
//     GSPLAT_V8_MIN_BLOCKS        (4/3/...)
//     GSPLAT_V8_MODE_RASTER_SOLO  (0/1)
//     GSPLAT_V8_MODE_FUSED        (0/1)
//     GSPLAT_V8_FUSED_SCHED_MODE  (0=Static, 1=Persistent)

#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "deform_mlp_v8_device.cuh"
#include "fusion_contract.cuh"
#include "raster_b32_device.cuh"

#ifndef GSPLAT_V8_DEFORM_TILE_ROWS
#define GSPLAT_V8_DEFORM_TILE_ROWS 32
#endif

#ifndef GSPLAT_V8_DEFORM_CHUNK_ROWS
#define GSPLAT_V8_DEFORM_CHUNK_ROWS GSPLAT_V8_DEFORM_TILE_ROWS
#endif

#ifndef GSPLAT_V8_BACKBONE_PREC
#define GSPLAT_V8_BACKBONE_PREC 0
#endif

#ifndef GSPLAT_V8_REUSE_WEIGHTS
#define GSPLAT_V8_REUSE_WEIGHTS 1
#endif

#ifndef GSPLAT_V8_RASTER_WARPS
#define GSPLAT_V8_RASTER_WARPS 8
#endif

#ifndef GSPLAT_V8_DEFORM_WARPS
#define GSPLAT_V8_DEFORM_WARPS 4
#endif

#ifndef GSPLAT_V8_DEFORM_COOP_MODE
#define GSPLAT_V8_DEFORM_COOP_MODE 0
#endif

#ifndef GSPLAT_V8_RASTER_BATCH_SIZE
#define GSPLAT_V8_RASTER_BATCH_SIZE 32
#endif

#ifndef GSPLAT_V8_MIN_BLOCKS
#define GSPLAT_V8_MIN_BLOCKS 4
#endif

#ifndef GSPLAT_V8_MODE_RASTER_SOLO
#define GSPLAT_V8_MODE_RASTER_SOLO 0
#endif

#ifndef GSPLAT_V8_MODE_FUSED
#define GSPLAT_V8_MODE_FUSED 0
#endif

#ifndef GSPLAT_V8_FUSED_SCHED_MODE
#define GSPLAT_V8_FUSED_SCHED_MODE 0
#endif

#ifndef GSPLAT_V8_RASTER_SOLO_MIN_BLOCKS
#if GSPLAT_V8_MODE_RASTER_SOLO
#define GSPLAT_V8_RASTER_SOLO_MIN_BLOCKS GSPLAT_V8_MIN_BLOCKS
#else
#define GSPLAT_V8_RASTER_SOLO_MIN_BLOCKS (GSPLAT_V8_RASTER_WARPS == 8 ? 6 : 4)
#endif
#endif

using torch::Tensor;

namespace {

constexpr int kTileRows = GSPLAT_V8_DEFORM_TILE_ROWS;
constexpr int kChunkRows = GSPLAT_V8_DEFORM_CHUNK_ROWS;
constexpr gsplat_v8::BackbonePrecision kBackbonePrec =
    static_cast<gsplat_v8::BackbonePrecision>(GSPLAT_V8_BACKBONE_PREC);
constexpr bool kReuseWeights = (GSPLAT_V8_REUSE_WEIGHTS != 0);
constexpr int kRasterWarps = GSPLAT_V8_RASTER_WARPS;
constexpr int kRasterBatchSize = GSPLAT_V8_RASTER_BATCH_SIZE;
constexpr int kDeformWarps = GSPLAT_V8_DEFORM_WARPS;
constexpr gsplat_v8::DeformCoopMode kDeformCoopMode =
    static_cast<gsplat_v8::DeformCoopMode>(GSPLAT_V8_DEFORM_COOP_MODE);
constexpr int kRasterThreads = kRasterWarps * 32;
constexpr int kDeformThreads = kDeformWarps * 32;
constexpr int kFusedThreads = kRasterThreads + kDeformThreads;
constexpr int kMinBlocks = GSPLAT_V8_MIN_BLOCKS;
constexpr int kRasterSoloMinBlocks = GSPLAT_V8_RASTER_SOLO_MIN_BLOCKS;

#if GSPLAT_V8_MODE_FUSED && (GSPLAT_V8_FUSED_SCHED_MODE == 1)
// Cache-line-separated int32 cursors (128 bytes apart) to avoid false sharing
// between Raster and Deform atomicAdd operations in persistent mode.
constexpr int kPersistentCursorStride = 32;
constexpr int kPersistentCursorElems = kPersistentCursorStride * 2;
#endif

static void check_tensor(const Tensor& t, at::ScalarType dtype, c10::Device device,
                         at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == device, name, " has wrong device");
    TORCH_CHECK(t.scalar_type() == dtype && t.is_contiguous(), name, " has wrong dtype/layout");
    TORCH_CHECK(t.sizes() == shape, name, " has wrong shape");
}

static gsplat_v8::RasterParamsV8 prepare_raster_v8(
    const std::vector<Tensor>& r, int64_t width, int64_t height, std::vector<Tensor>& out) {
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
    out = {
        torch::empty({1, height, width, 4}, options),
        torch::empty({1, height, width, 1}, options),
        torch::empty({1, height, width}, options.dtype(at::kInt)),
    };
    return {
        reinterpret_cast<const float2*>(r[0].data_ptr<float>()),
        reinterpret_cast<const float3*>(r[1].data_ptr<float>()),
        r[2].data_ptr<float>(),
        r[3].data_ptr<float>(),
        r[4].data_ptr<int>(),
        r[5].data_ptr<int>(),
        r[6].data_ptr<float>(),
        out[0].data_ptr<float>(),
        out[1].data_ptr<float>(),
        out[2].data_ptr<int>(),
        static_cast<int>(width),
        static_cast<int>(height),
        tw,
        th,
        static_cast<int>(r[5].numel()),
    };
}

// Cache transposed low-precision backbone weight [128, 32] keyed on source pointer & dtype.
struct LowpWeightCacheKey {
    const void* ptr;
    int device_index;
    int prec;
    bool operator==(const LowpWeightCacheKey& o) const {
        return ptr == o.ptr && device_index == o.device_index && prec == o.prec;
    }
};

struct LowpWeightCacheHash {
    size_t operator()(const LowpWeightCacheKey& k) const {
        return std::hash<const void*>{}(k.ptr) ^
               (static_cast<size_t>(k.device_index) << 1) ^
               (static_cast<size_t>(k.prec) << 4);
    }
};

const void* get_or_convert_lowp_backbone_weight(const Tensor& w_f32) {
    if constexpr (kBackbonePrec == gsplat_v8::BackbonePrecision::kFp32) {
        return nullptr;
    } else {
        static std::mutex mu;
        static std::unordered_map<LowpWeightCacheKey, Tensor, LowpWeightCacheHash> cache;
        const LowpWeightCacheKey key{
            w_f32.data_ptr(), w_f32.device().index(), static_cast<int>(kBackbonePrec)};
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(key);
        if (it == cache.end()) {
            const auto target_dtype =
                (kBackbonePrec == gsplat_v8::BackbonePrecision::kFp16) ? at::kHalf : at::kBFloat16;
            Tensor converted = w_f32.transpose(0, 1).contiguous().to(target_dtype);
            it = cache.emplace(key, std::move(converted)).first;
        }
        return it->second.data_ptr();
    }
}

static gsplat_v8::DeformMlpV8Params prepare_deform_v8(
    const std::vector<Tensor>& d, c10::Device device, std::vector<Tensor>& out_append) {
    TORCH_CHECK(d.size() == 7 && d[0].is_cuda() && d[0].dim() == 2,
                "expected seven CUDA MLP operands");
    const int64_t rows = d[0].size(0);
    TORCH_CHECK(rows <= INT_MAX - kTileRows, "row count exceeds int32 ABI");

    check_tensor(d[0], at::kFloat, device, {rows, gsplat_v8::kDeformInput}, "features");
    check_tensor(d[1], at::kFloat, device, {gsplat_v8::kDeformInput, 128}, "backbone_weight");
    check_tensor(d[2], at::kFloat, device, {128}, "backbone_bias");
    check_tensor(d[3], at::kHalf, device, {5, 128, 128}, "first_weights");
    check_tensor(d[4], at::kFloat, device, {5, 128}, "first_biases");
    check_tensor(d[5], at::kHalf, device, {112, 128}, "packed_tail_weights");
    check_tensor(d[6], at::kFloat, device, {59}, "tail_biases");

    const size_t base_idx = out_append.size();
    constexpr int widths[] = {3, 3, 4, 1, 48};
    for (int i = 0; i < gsplat_v8::kActiveHeads; ++i) {
        const int width = widths[i];
        out_append.push_back(torch::empty({rows, width}, d[0].options()));
    }

    gsplat_v8::DeformMlpV8Params p{};
    p.features = d[0].data_ptr<float>();
    p.backbone_weight_f32 = d[1].data_ptr<float>();
    p.backbone_weight_lowp = get_or_convert_lowp_backbone_weight(d[1]);
    p.backbone_bias = d[2].data_ptr<float>();
    p.first_weights = reinterpret_cast<const half*>(d[3].data_ptr());
    p.first_biases = d[4].data_ptr<float>();
    p.packed_tail_weights = reinterpret_cast<const half*>(d[5].data_ptr());
    p.tail_biases = d[6].data_ptr<float>();
    p.rows = static_cast<int>(rows);
    for (int i = 0; i < gsplat_v8::kActiveHeads; ++i) {
        p.outputs[i] = out_append[base_idx + i].data_ptr<float>();
    }
    return p;
}

#if GSPLAT_V8_MODE_FUSED && (GSPLAT_V8_FUSED_SCHED_MODE == 0)

__device__ __forceinline__ int tile_candidates_v8(
    const gsplat_v8::RasterParamsV8& p, int tile) {
    const int tiles = p.tile_width * p.tile_height;
    return (tile == tiles - 1 ? p.intersections : p.offsets[tile + 1]) - p.offsets[tile];
}

// Partition [0, tiles) into `groups` disjoint contiguous intervals (0 < groups < tiles)
// and return the interval index in [0, groups) if `block` has the highest Gaussian
// candidate count in its interval (strict-greater tie-break), else -1.
__device__ __forceinline__ int candidate_group_rank_v8(
    const gsplat_v8::RasterParamsV8& p, int groups, int block) {
    const int tiles = p.tile_width * p.tile_height;
    if (groups <= 0 || groups >= tiles || block < 0 || block >= tiles) {
        return -1;
    }
    const long long group =
        ((static_cast<long long>(block) + 1) * groups - 1) / tiles;
    const int begin = static_cast<int>((group * tiles) / groups);
    const int end = static_cast<int>(((group + 1) * tiles) / groups);
    int best = begin;
    int best_count = tile_candidates_v8(p, begin);
    for (int t = begin + 1; t < end; ++t) {
        const int count = tile_candidates_v8(p, t);
        if (count > best_count) {
            best = t;
            best_count = count;
        }
    }
    return best == block ? static_cast<int>(group) : -1;
}

#endif  // GSPLAT_V8_MODE_FUSED && (GSPLAT_V8_FUSED_SCHED_MODE == 0)

#if GSPLAT_V8_MODE_FUSED && (GSPLAT_V8_FUSED_SCHED_MODE == 1)

static int* get_persistent_cursors(c10::Device device) {
    static std::mutex mu;
    static std::unordered_map<int, Tensor> cache;
    const int dev_idx = device.index();
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(dev_idx);
    if (it == cache.end()) {
        auto opts = torch::TensorOptions().dtype(at::kInt).device(device);
        it = cache.emplace(dev_idx, torch::zeros({kPersistentCursorElems}, opts)).first;
    }
    return it->second.data_ptr<int>();
}

#endif  // GSPLAT_V8_MODE_FUSED && (GSPLAT_V8_FUSED_SCHED_MODE == 1)

}  // namespace

extern "C" __global__ __launch_bounds__(kDeformThreads)
void gsplat_v8_deform_standalone_kernel(gsplat_v8::DeformMlpV8Params params) {
    __shared__ gsplat_v8::DeformScratchV8<kTileRows, kChunkRows> scratch;
    __shared__ gsplat_v8::DeformMlpV8Params shared_params;
    using DeformSync =
        gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kDeformThreads>;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) shared_params = params;
    DeformSync{}.sync();
    const int total_tiles = (shared_params.rows + kTileRows - 1) / kTileRows;
    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles;
         tile += static_cast<int>(gridDim.x)) {
        gsplat_v8::deform_mlp_v8_tile_device<kTileRows, kBackbonePrec, kReuseWeights, kChunkRows, kDeformWarps, kDeformCoopMode>(
            shared_params, scratch, tile, tid, DeformSync{});
    }
}

extern "C" __global__ __launch_bounds__(kRasterThreads, kRasterSoloMinBlocks)
void gsplat_v8_raster_standalone_kernel(const __grid_constant__ gsplat_v8::RasterParamsV8 params) {
    __shared__ gsplat_v8::RasterScratchB32<kRasterBatchSize> scratch;
    const int tiles = params.tile_width * params.tile_height;
    const int tile = static_cast<int>(blockIdx.x);
    if (tile < tiles) {
        gsplat_v8::raster_tile_device<kRasterWarps, kRasterBatchSize>(
            params, scratch, tile, static_cast<int>(threadIdx.x));
    }
}

#if GSPLAT_V8_MODE_FUSED

#if GSPLAT_V8_FUSED_SCHED_MODE == 0

extern "C" __global__ __launch_bounds__(kFusedThreads, kMinBlocks)
void gsplat_v8_fused_static_kernel(
    const __grid_constant__ gsplat_v8::RasterParamsV8 raster,
    const __grid_constant__ gsplat_v8::DeformMlpV8Params deform,
    int mode,
    unsigned long long* timing,
    bool candidate_aware,
    int* assignments) {
    __shared__ gsplat_v8::RasterScratchB32<kRasterBatchSize> raster_scratch;
    __shared__ gsplat_v8::DeformScratchV8<kTileRows, kChunkRows> deform_scratch;
    __shared__ gsplat_v8::DeformMlpV8Params shared_deform;
    __shared__ int shared_rank;

    const int tid = static_cast<int>(threadIdx.x);
    const int block = static_cast<int>(blockIdx.x);
    const int grid = static_cast<int>(gridDim.x);
    const int raster_tiles = raster.tile_width * raster.tile_height;

    if (tid < kRasterThreads) {
        const bool active = (mode != 1) && (block < raster_tiles);
        if (timing && tid == 0) {
            timing[block * 4 + 0] = active ? clock64() : 0ULL;
            timing[block * 4 + 1] = 0ULL;
        }
        if (active) {
            if (grid == raster_tiles) {
                gsplat_v8::raster_tile_device<kRasterWarps, kRasterBatchSize>(
                    raster, raster_scratch, block, tid);
            } else {
                using RasterSync =
                    gsplat_v8::NamedBarrierSync<gsplat_v8::kRasterBarId, kRasterThreads>;
                for (int tile = block; tile < raster_tiles; tile += grid) {
                    gsplat_v8::raster_tile_device<kRasterWarps, kRasterBatchSize>(
                        raster, raster_scratch, tile, tid);
                    if (tile + grid < raster_tiles) {
                        RasterSync{}.sync();
                    }
                }
            }
        }
        if (timing && tid == 0 && active) {
            timing[block * 4 + 1] = clock64();
        }
        return;
    }

    const int d_tid = tid - kRasterThreads;
    const int deform_tiles = (deform.rows + kTileRows - 1) / kTileRows;
    const bool deform_enabled = (mode != 0) && (deform_tiles > 0);
    const bool ca_under =
        candidate_aware && (grid == raster_tiles) && (deform_tiles < raster_tiles);
    const bool ca_over =
        candidate_aware && (grid == raster_tiles) &&
        (deform_tiles > raster_tiles) && (deform_tiles - raster_tiles < raster_tiles);

    if (d_tid == 0) {
        if (deform_enabled) {
            shared_deform = deform;
            if (ca_under) {
                shared_rank = candidate_group_rank_v8(raster, deform_tiles, block);
            } else if (ca_over) {
                shared_rank = candidate_group_rank_v8(raster, deform_tiles - raster_tiles, block);
            } else {
                shared_rank = -1;
            }
        } else {
            shared_rank = -1;
        }
    }

    using DeformSync =
        gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kDeformThreads>;
    if (!deform_enabled) {
        if (timing && d_tid == 0) {
            timing[block * 4 + 2] = 0ULL;
            timing[block * 4 + 3] = 0ULL;
        }
        if (assignments && d_tid == 0) {
            assignments[block * 4 + 0] = 0;
            assignments[block * 4 + 1] = -1;
            assignments[block * 4 + 2] = (ca_under || ca_over) ? 1 : 0;
            assignments[block * 4 + 3] =
                (block < raster_tiles) ? tile_candidates_v8(raster, block) : 0;
        }
        return;
    }

    DeformSync{}.sync();
    const int rank = shared_rank;

    bool active = false;
    int deform_count = 0;
    if (ca_under) {
        active = (rank >= 0);
        deform_count = active ? 1 : 0;
    } else if (ca_over) {
        active = true;
        deform_count = 1 + (rank >= 0 ? 1 : 0);
    } else {
        active = (block < deform_tiles);
        deform_count = active ? (1 + (deform_tiles - 1 - block) / grid) : 0;
    }

    if (timing && d_tid == 0) {
        timing[block * 4 + 2] = active ? clock64() : 0ULL;
        timing[block * 4 + 3] = 0ULL;
    }
    if (assignments && d_tid == 0) {
        assignments[block * 4 + 0] = deform_count;
        assignments[block * 4 + 1] = rank;
        assignments[block * 4 + 2] = ca_under ? 1 : (ca_over ? 2 : 0);
        assignments[block * 4 + 3] =
            (block < raster_tiles) ? tile_candidates_v8(raster, block) : 0;
    }

    if (ca_under) {
        if (rank >= 0) {
            gsplat_v8::deform_mlp_v8_tile_device<kTileRows, kBackbonePrec, kReuseWeights, kChunkRows, kDeformWarps, kDeformCoopMode>(
                shared_deform, deform_scratch, rank, d_tid, DeformSync{});
        }
    } else if (ca_over) {
        gsplat_v8::deform_mlp_v8_tile_device<kTileRows, kBackbonePrec, kReuseWeights, kChunkRows, kDeformWarps, kDeformCoopMode>(
            shared_deform, deform_scratch, block, d_tid, DeformSync{});
        if (rank >= 0) {
            gsplat_v8::deform_mlp_v8_tile_device<kTileRows, kBackbonePrec, kReuseWeights, kChunkRows, kDeformWarps, kDeformCoopMode>(
                shared_deform, deform_scratch, raster_tiles + rank, d_tid, DeformSync{});
        }
    } else {
        for (int tile = block; tile < deform_tiles; tile += grid) {
            gsplat_v8::deform_mlp_v8_tile_device<kTileRows, kBackbonePrec, kReuseWeights, kChunkRows, kDeformWarps, kDeformCoopMode>(
                shared_deform, deform_scratch, tile, d_tid, DeformSync{});
        }
    }

    if (timing && d_tid == 0 && active) {
        timing[block * 4 + 3] = clock64();
    }
}

#else  // GSPLAT_V8_FUSED_SCHED_MODE == 1

extern "C" __global__ __launch_bounds__(kFusedThreads, kMinBlocks)
void gsplat_v8_fused_persistent_kernel(
    const __grid_constant__ gsplat_v8::RasterParamsV8 raster,
    const __grid_constant__ gsplat_v8::DeformMlpV8Params deform,
    int* raster_cursor,
    int* deform_cursor,
    int mode,
    unsigned long long* timing,
    int* assignments) {
    __shared__ gsplat_v8::RasterScratchB32<kRasterBatchSize> raster_scratch;
    __shared__ gsplat_v8::DeformScratchV8<kTileRows, kChunkRows> deform_scratch;
    __shared__ gsplat_v8::DeformMlpV8Params shared_deform;
    __shared__ int shared_raster_tile;
    __shared__ int shared_deform_tile;

    const int tid = static_cast<int>(threadIdx.x);
    const int block = static_cast<int>(blockIdx.x);

    if (tid < kRasterThreads) {
        const int raster_tiles = raster.tile_width * raster.tile_height;
        const bool active = (mode != 1) && (raster_tiles > 0);
        if (timing && tid == 0) {
            timing[block * 4 + 0] = active ? clock64() : 0ULL;
            timing[block * 4 + 1] = 0ULL;
        }
        int processed = 0;
        if (active) {
            using RasterSync =
                gsplat_v8::NamedBarrierSync<gsplat_v8::kRasterBarId, kRasterThreads>;
            while (true) {
                if (tid == 0) {
                    shared_raster_tile = atomicAdd(raster_cursor, 1);
                }
                RasterSync{}.sync();
                const int tile = shared_raster_tile;
                if (tile >= raster_tiles) {
                    break;
                }
                gsplat_v8::raster_tile_device<kRasterWarps, kRasterBatchSize>(
                    raster, raster_scratch, tile, tid);
                if (assignments) {
                    ++processed;
                }
                // Guard both shared_raster_tile and raster_scratch across tile boundaries,
                // including empty tiles that skip the inner batch loop.
                RasterSync{}.sync();
            }
        }
        if (timing && tid == 0 && active) {
            timing[block * 4 + 1] = clock64();
        }
        if (assignments && tid == 0) {
            assignments[block * 4 + 1] = processed;
            assignments[block * 4 + 2] = 1;
            assignments[block * 4 + 3] = 0;
        }
        return;
    }

    const int d_tid = tid - kRasterThreads;
    const int deform_tiles = (deform.rows + kTileRows - 1) / kTileRows;
    const bool active = (mode != 0) && (deform_tiles > 0);
    if (timing && d_tid == 0) {
        timing[block * 4 + 2] = active ? clock64() : 0ULL;
        timing[block * 4 + 3] = 0ULL;
    }
    int processed = 0;
    if (active) {
        using DeformSync =
            gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kDeformThreads>;
        if (d_tid == 0) {
            shared_deform = deform;
        }
        while (true) {
            if (d_tid == 0) {
                shared_deform_tile = atomicAdd(deform_cursor, 1);
            }
            DeformSync{}.sync();
            const int tile = shared_deform_tile;
            if (tile >= deform_tiles) {
                break;
            }
            // deform_mlp_v8_tile_device ends with DeformSync{}.sync() for all valid tiles,
            // ensuring shared_deform_tile and deform_scratch are safe before the next claim.
            gsplat_v8::deform_mlp_v8_tile_device<kTileRows, kBackbonePrec, kReuseWeights, kChunkRows, kDeformWarps, kDeformCoopMode>(
                shared_deform, deform_scratch, tile, d_tid, DeformSync{});
            if (assignments) {
                ++processed;
            }
        }
    }
    if (timing && d_tid == 0 && active) {
        timing[block * 4 + 3] = clock64();
    }
    if (assignments && d_tid == 0) {
        assignments[block * 4 + 0] = processed;
    }
}

static int default_persistent_blocks(c10::Device device) {
    static std::mutex mu;
    static std::unordered_map<int, int> cache;
    const int dev_idx = device.index();
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(dev_idx);
    if (it == cache.end()) {
        int sm_count = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(
            &sm_count, cudaDevAttrMultiProcessorCount, dev_idx));
        int active = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active, gsplat_v8_fused_persistent_kernel, kFusedThreads, 0));
        const int blocks = std::max(1, sm_count * std::max(1, active));
        it = cache.emplace(dev_idx, blocks).first;
    }
    return it->second;
}

#endif  // GSPLAT_V8_FUSED_SCHED_MODE

#endif  // GSPLAT_V8_MODE_FUSED

std::vector<Tensor> gsplat_v8_mlp_forward(const std::vector<Tensor>& d, int64_t blocks) {
    TORCH_CHECK(!at::GradMode::is_enabled(), "gsplat_v8 MLP is inference-only");
    TORCH_CHECK(d.size() == 7 && d[0].is_cuda() && d[0].dim() == 2,
                "expected seven CUDA MLP operands");
    TORCH_CHECK(blocks >= 0 && blocks <= INT_MAX, "invalid MLP block count");
    const auto device = d[0].device();
    c10::cuda::CUDAGuard guard(device);

    std::vector<Tensor> out;
    out.reserve(5);
    const auto p = prepare_deform_v8(d, device, out);

    if (p.rows > 0) {
        const int default_grid = (p.rows + kTileRows - 1) / kTileRows;
        const int grid = blocks > 0 ? static_cast<int>(blocks) : default_grid;
        gsplat_v8_deform_standalone_kernel<<<grid, kDeformThreads, 0,
                                             c10::cuda::getCurrentCUDAStream()>>>(p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

std::vector<Tensor> gsplat_v8_raster_forward(
    const std::vector<Tensor>& r, int64_t width, int64_t height) {
    TORCH_CHECK(!at::GradMode::is_enabled(), "gsplat_v8 raster is inference-only");
    TORCH_CHECK(r.size() == 7 && r[0].is_cuda(), "expected seven CUDA raster tensors");
    c10::cuda::CUDAGuard guard(r[0].device());
    std::vector<Tensor> out;
    const auto raster = prepare_raster_v8(r, width, height, out);
    const int grid = raster.tile_width * raster.tile_height;
    gsplat_v8_raster_standalone_kernel<<<grid, kRasterThreads, 0,
                                         c10::cuda::getCurrentCUDAStream()>>>(raster);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<Tensor> gsplat_v8_mixed_forward(
    const std::vector<Tensor>& r, const std::vector<Tensor>& d,
    int64_t width, int64_t height, int64_t blocks, int64_t mode,
    bool profile, bool candidate_aware) {
#if !GSPLAT_V8_MODE_FUSED
    (void)r;
    (void)d;
    (void)width;
    (void)height;
    (void)blocks;
    (void)mode;
    (void)profile;
    (void)candidate_aware;
    TORCH_CHECK(false, "gsplat_v8 mixed forward is not implemented in standalone v8 variants");
#else
    TORCH_CHECK(!at::GradMode::is_enabled(), "gsplat_v8 mixed is inference-only");
    TORCH_CHECK(r.size() == 7 && d.size() == 7, "expected seven raster and seven MLP tensors");
    TORCH_CHECK(mode >= 0 && mode <= 5 && blocks >= 0 && blocks <= INT_MAX,
                "invalid mode or physical block count");
    TORCH_CHECK(r[0].is_cuda(), "expected CUDA raster inputs");

    const auto device = r[0].device();
    c10::cuda::CUDAGuard guard(device);

    std::vector<Tensor> out;
    out.reserve(10);
    const auto rp = prepare_raster_v8(r, width, height, out);
    const auto dp = prepare_deform_v8(d, device, out);

    const int raster_tiles = rp.tile_width * rp.tile_height;
#if GSPLAT_V8_FUSED_SCHED_MODE == 1
    const int physical =
        (blocks == 0) ? default_persistent_blocks(device) : static_cast<int>(blocks);
#else
    const int physical = (blocks == 0) ? raster_tiles : static_cast<int>(blocks);
#endif

    const auto options = r[0].options();
    out.push_back(torch::empty({profile ? physical : 0, 4}, options.dtype(at::kLong)));
    out.push_back(torch::empty({profile ? physical : 0, 4}, options.dtype(at::kInt)));

    auto stream = c10::cuda::getCurrentCUDAStream();
    if (mode <= 2) {
#if GSPLAT_V8_FUSED_SCHED_MODE == 0
        gsplat_v8_fused_static_kernel<<<physical, kFusedThreads, 0, stream>>>(
            rp, dp, static_cast<int>(mode),
            profile ? reinterpret_cast<unsigned long long*>(out[out.size() - 2].data_ptr<int64_t>()) : nullptr,
            candidate_aware,
            profile ? out.back().data_ptr<int>() : nullptr);
#else
        (void)candidate_aware;
        int* cursors = get_persistent_cursors(device);
        C10_CUDA_CHECK(cudaMemsetAsync(
            cursors, 0, kPersistentCursorElems * sizeof(int), stream));
        gsplat_v8_fused_persistent_kernel<<<physical, kFusedThreads, 0, stream>>>(
            rp, dp,
            cursors,
            cursors + kPersistentCursorStride,
            static_cast<int>(mode),
            profile ? reinterpret_cast<unsigned long long*>(out[out.size() - 2].data_ptr<int64_t>()) : nullptr,
            profile ? out.back().data_ptr<int>() : nullptr);
#endif
    } else {
        TORCH_CHECK(!profile, "subgroup profiling requires a mixed-envelope mode (0/1/2)");
        if (mode != 5) {
            gsplat_v8_raster_standalone_kernel<<<raster_tiles, kRasterThreads, 0, stream>>>(rp);
        }
        if (mode != 4 && dp.rows > 0) {
            const int d_grid =
                blocks > 0 ? physical : (dp.rows + kTileRows - 1) / kTileRows;
            gsplat_v8_deform_standalone_kernel<<<d_grid, kDeformThreads, 0, stream>>>(
                dp);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
#endif
}

static std::vector<int64_t> query_kernel_resources(const void* kernel, int threads) {
    cudaFuncAttributes a{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&a, kernel));
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, 0));
    return {a.numRegs, static_cast<int64_t>(a.sharedSizeBytes),
            static_cast<int64_t>(a.localSizeBytes), a.maxThreadsPerBlock, active};
}

std::vector<int64_t> gsplat_v8_resources() {
#if GSPLAT_V8_MODE_FUSED
#if GSPLAT_V8_FUSED_SCHED_MODE == 0
    return query_kernel_resources(
        reinterpret_cast<const void*>(gsplat_v8_fused_static_kernel),
        kFusedThreads);
#else
    return query_kernel_resources(
        reinterpret_cast<const void*>(gsplat_v8_fused_persistent_kernel),
        kFusedThreads);
#endif
#elif GSPLAT_V8_MODE_RASTER_SOLO
    return query_kernel_resources(
        reinterpret_cast<const void*>(gsplat_v8_raster_standalone_kernel),
        kRasterThreads);
#else
    return query_kernel_resources(
        reinterpret_cast<const void*>(gsplat_v8_deform_standalone_kernel),
        kDeformThreads);
#endif
}

std::vector<std::vector<int64_t>> gsplat_v8_standalone_resources() {
    return {
        query_kernel_resources(
            reinterpret_cast<const void*>(gsplat_v8_raster_standalone_kernel),
            kRasterThreads),
        query_kernel_resources(
            reinterpret_cast<const void*>(gsplat_v8_deform_standalone_kernel),
            kDeformThreads),
    };
}
