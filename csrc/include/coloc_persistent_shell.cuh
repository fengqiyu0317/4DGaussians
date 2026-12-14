// Shared Persistent Colocation 3-slot adaptive early-stop shell and host workspace utilities.
//
// Structure:
// - Device-side 3-slot control protocol (ctrl[0]=raster_cursor, ctrl[1]=deform_cursor,
//   ctrl[2]=2-bit stop_mask) with acquire-ordered cross-SM reads (ld.global.acquire.gpu.b32)
//   and subgroup-uniform tile claim helpers for both Colocation and Solo/Tail Persistent kernels.
// - Optional host-side per-device workspace cache (enabled when PyTorch CUDA headers are included)
//   managing the 3-int control buffer and high-water-mark Per-CTA FP32 L2 scratch with
//   cudaStreamIsCapturing guards to preserve CUDA Graph address stability.
//
// Usage:
//   #include "fusion_contract.cuh"
//   #include "coloc_persistent_shell.cuh"
//   // Device loop in Persistent Solo/Tail kernel:
//   while (true) {
//       const int tile = gsplat_coloc::claim_solo_cursor_tile(
//           cursor_ptr, total_tiles, shared_tile, tid, sync);
//       if (tile >= total_tiles) break;
//       ...
//   }

#pragma once

#include <cuda_runtime.h>

namespace gsplat_coloc {

constexpr int kCtrlSlots = 3;
constexpr int kCtrlRasterCursor = 0;
constexpr int kCtrlDeformCursor = 1;
constexpr int kCtrlStopMask = 2;

constexpr int kStopDeformBit = 1;  // bit 0: Raster exhausted -> stop Deform
constexpr int kStopRasterBit = 2;  // bit 1: Deform exhausted -> stop Raster

// Acquire-ordered GPU-scope 32-bit load to prevent compiler loop hoisting and
// weak-memory reordering when observing cross-SM cursor and stop_mask updates.
__device__ __forceinline__ int load_ctrl_acquire(const int* addr) {
    int val;
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];"
                 : "=r"(val)
                 : "l"(addr)
                 : "memory");
    return val;
}

// Leader-driven tile claim for the Raster subgroup in a Persistent Colocation kernel.
// When early-stopped, does not consume raster_cursor; when uniquely reaching
// t == raster_tiles without being stopped, checks remaining Deform tiles before
// setting bit 0 of stop_mask.
template <typename SyncPolicy>
__device__ __forceinline__ int claim_coloc_raster_tile(
    int* ctrl,
    int raster_tiles,
    int deform_tiles,
    int early_stop_mode,
    int min_stop_tiles,
    int& shared_tile,
    int tid,
    const SyncPolicy& sync) {
    if (tid == 0) {
        const int stopped =
            (early_stop_mode & kStopRasterBit) ? (load_ctrl_acquire(&ctrl[kCtrlStopMask]) & kStopRasterBit) : 0;
        const int t = stopped ? (raster_tiles + 1) : atomicAdd(&ctrl[kCtrlRasterCursor], 1);
        shared_tile = t;
        if (!stopped && t == raster_tiles && (early_stop_mode & kStopDeformBit)) {
            const int rem_d = deform_tiles - load_ctrl_acquire(&ctrl[kCtrlDeformCursor]);
            if (rem_d >= min_stop_tiles) {
                atomicOr(&ctrl[kCtrlStopMask], kStopDeformBit);
            }
        }
    }
    sync.sync();
    return shared_tile;
}

// Leader-driven tile claim for the Deform subgroup in a Persistent Colocation kernel.
// Symmetric counterpart to claim_coloc_raster_tile: sets bit 1 of stop_mask only.
template <typename SyncPolicy>
__device__ __forceinline__ int claim_coloc_deform_tile(
    int* ctrl,
    int raster_tiles,
    int deform_tiles,
    int early_stop_mode,
    int min_stop_tiles,
    int& shared_tile,
    int d_tid,
    const SyncPolicy& sync) {
    if (d_tid == 0) {
        const int stopped =
            (early_stop_mode & kStopDeformBit) ? (load_ctrl_acquire(&ctrl[kCtrlStopMask]) & kStopDeformBit) : 0;
        const int t = stopped ? (deform_tiles + 1) : atomicAdd(&ctrl[kCtrlDeformCursor], 1);
        shared_tile = t;
        if (!stopped && t == deform_tiles && (early_stop_mode & kStopRasterBit)) {
            const int rem_r = raster_tiles - load_ctrl_acquire(&ctrl[kCtrlRasterCursor]);
            if (rem_r >= min_stop_tiles) {
                atomicOr(&ctrl[kCtrlStopMask], kStopRasterBit);
            }
        }
    }
    sync.sync();
    return shared_tile;
}

// Leader-driven tile claim for Persistent Solo and Tail kernels sharing a cursor.
// Never allows per-thread early return on a mutable cursor before subgroup barrier,
// guaranteeing subgroup-uniform exit across all warps in the CTA.
template <typename SyncPolicy>
__device__ __forceinline__ int claim_solo_cursor_tile(
    int* cursor_ptr,
    int total_tiles,
    int& shared_tile,
    int tid,
    const SyncPolicy& sync) {
    if (tid == 0) {
        const int cur = load_ctrl_acquire(cursor_ptr);
        shared_tile = (cur >= total_tiles) ? total_tiles : atomicAdd(cursor_ptr, 1);
    }
    sync.sync();
    return shared_tile;
}

#if defined(TORCH_API_INCLUDE_EXTENSION_H) && defined(C10_CUDA_CHECK)

#include <mutex>
#include <unordered_map>

inline bool is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

inline int default_persistent_blocks_for(
    const void* kernel,
    int threads,
    size_t dyn_smem,
    int dev_idx) {
    int sm_count = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &sm_count, cudaDevAttrMultiProcessorCount, dev_idx));
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, kernel, threads, dyn_smem));
    return (sm_count > 0 && active > 0) ? (sm_count * active) : 1;
}

// Per-device workspace holding the 3-int Persistent control buffer and optional
// high-water-mark Per-CTA FP32 L2 scratch.
// Contract:
// - Warm up before CUDA Graph capture; allocations/resizes during capture fail fast.
// - Keep workspace capacity unchanged across a live Graph's lifetime.
// - Single default workspace per device is intended for serialized same-device calls.
class PerDeviceColocWorkspace {
  public:
    int* get_ctrl(const at::Device& device, cudaStream_t stream) {
        const int dev_idx = device.index();
        std::lock_guard<std::mutex> lock(mu_);
        auto it = ctrl_cache_.find(dev_idx);
        if (it == ctrl_cache_.end()) {
            TORCH_CHECK(
                !is_stream_capturing(stream),
                "Persistent control buffer cannot be allocated during CUDA Graph capture; "
                "warm up outside capture first");
            auto opts = at::TensorOptions().dtype(at::kInt).device(device);
            it = ctrl_cache_.emplace(dev_idx, at::zeros({kCtrlSlots}, opts)).first;
        }
        return it->second.data_ptr<int>();
    }

    float* get_cta_scratch(
        const at::Device& device,
        cudaStream_t stream,
        int required_ctas,
        int initial_hwm_ctas,
        int tile_rows,
        int row_stride) {
        TORCH_CHECK(required_ctas > 0 && tile_rows > 0 && row_stride > 0,
                    "Invalid cta_scratch dimensions");
        const int dev_idx = device.index();
        std::lock_guard<std::mutex> lock(mu_);
        auto it = scratch_cache_.find(dev_idx);
        const bool need_init = (it == scratch_cache_.end());
        const bool need_grow =
            !need_init &&
            (required_ctas > it->second.allocated_ctas ||
             tile_rows != it->second.tile_rows ||
             row_stride != it->second.row_stride);
        if (need_init || need_grow) {
            TORCH_CHECK(
                !is_stream_capturing(stream),
                "Per-CTA scratch cannot be allocated or resized during CUDA Graph capture; "
                "pre-warm with the maximum required block count before capture");
            const int alloc_ctas = need_init
                ? (required_ctas > initial_hwm_ctas ? required_ctas : initial_hwm_ctas)
                : required_ctas;
            auto opts = at::TensorOptions().dtype(at::kFloat).device(device);
            ScratchEntry entry{
                at::empty({alloc_ctas, tile_rows, row_stride}, opts),
                alloc_ctas,
                tile_rows,
                row_stride,
            };
            if (need_init) {
                it = scratch_cache_.emplace(dev_idx, std::move(entry)).first;
            } else {
                it->second = std::move(entry);
            }
        }
        return it->second.tensor.data_ptr<float>();
    }

  private:
    struct ScratchEntry {
        at::Tensor tensor;
        int allocated_ctas;
        int tile_rows;
        int row_stride;
    };

    std::mutex mu_;
    std::unordered_map<int, at::Tensor> ctrl_cache_;
    std::unordered_map<int, ScratchEntry> scratch_cache_;
};

#endif  // TORCH_API_INCLUDE_EXTENSION_H && C10_CUDA_CHECK

}  // namespace gsplat_coloc
