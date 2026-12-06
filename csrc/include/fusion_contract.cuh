// Shared Fusion-Ready synchronization contract for standalone and fused kernels.
//
// Structure:
// - Defines static named-barrier IDs so Raster and Deform subgroups never collide
//   or fall back to CTA-wide __syncthreads().
// - Provides compile-time subgroup sync and popcount reduction primitives.
//
// Usage:
//   #include "fusion_contract.cuh"
//   using DeformSync = gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, 128>;
//   DeformSync{}.sync();

#pragma once

namespace gsplat_v8 {

constexpr int kRasterBarId = 1;
constexpr int kDeformBarId = 2;

template <int BarId, int Threads>
struct NamedBarrierSync {
    static_assert(BarId >= 0 && BarId < 16, "PTX named barrier ID must be in [0, 15]");
    static_assert(Threads > 0 && (Threads % 32 == 0), "Subgroup thread count must be warp-aligned");

    __device__ __forceinline__ void sync() const {
        asm volatile("bar.sync %0, %1;" : : "n"(BarId), "n"(Threads) : "memory");
    }
};

template <int BarId, int Threads>
__device__ __forceinline__ int subgroup_popc(bool pred) {
    static_assert(BarId >= 0 && BarId < 16, "PTX named barrier ID must be in [0, 15]");
    static_assert(Threads > 0 && (Threads % 32 == 0), "Subgroup thread count must be warp-aligned");
    int count = 0;
    const int p = pred ? 1 : 0;
    asm volatile(
        "{ .reg .pred p; setp.ne.s32 p, %1, 0; bar.red.popc.u32 %0, %2, %3, p; }"
        : "=r"(count)
        : "r"(p), "n"(BarId), "n"(Threads)
        : "memory");
    return count;
}

}  // namespace gsplat_v8
