// Thin CUDA kernel entry points and host launchers for multi-model Deform evaluation.
//
// Structure:
// - Compile-time selector GSPLAT_DM_KIND selects one variant per JIT module:
//     1: E-D3DGS fused v2 (PTX cp.async double-buffered dual-branch, TileRows in {16,32,64})
//     2: E-D3DGS fused v8_split (2x deform_mlp_v8_tile_device + coalesced residual/activate merge)
//     3: Deformable-3D-Gaussians decoupled prefix_solo (timenet + coalesced sincosf PE pack)
//     4: Deformable-3D-Gaussians fused upstream (MlpScratch + WMMA trunk/heads, TileRows x Threads)
// - Exposes forward(...) and resources() to bindings_deform_models.cpp.
//
// Usage:
//   Compiled via loader.load_deform_model_extension(variant).

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <climits>
#include <vector>

#include "fusion_contract.cuh"

#ifndef GSPLAT_DM_KIND
#define GSPLAT_DM_KIND 1
#endif

#ifndef GSPLAT_DM_TILE_ROWS
#define GSPLAT_DM_TILE_ROWS 16
#endif

#ifndef GSPLAT_DM_THREADS
#define GSPLAT_DM_THREADS 128
#endif

#ifndef GSPLAT_DM_BACKBONE_PREC
#define GSPLAT_DM_BACKBONE_PREC 1
#endif

#ifndef GSPLAT_DM_DEFORM_WARPS
#define GSPLAT_DM_DEFORM_WARPS 4
#endif

#ifndef GSPLAT_DM_DEFORM_COOP_MODE
#define GSPLAT_DM_DEFORM_COOP_MODE 0
#endif

#ifndef GSPLAT_DM_SPLIT_LAYER
#define GSPLAT_DM_SPLIT_LAYER 0
#endif

#ifndef GSPLAT_DM_MIN_BLOCKS
#define GSPLAT_DM_MIN_BLOCKS 0
#endif

using at::Tensor;

namespace {

inline void check_tensor(
    const Tensor& t,
    at::IntArrayRef shape,
    at::ScalarType dtype,
    const at::Device& device,
    const char* name) {
    TORCH_CHECK(
        t.is_cuda() && t.device() == device && t.is_contiguous() &&
            t.scalar_type() == dtype && t.sizes() == shape,
        name, " has invalid device, dtype, contiguity, or shape");
}

inline std::vector<int64_t> query_kernel_resources(
    const void* kernel,
    int threads,
    int tile_rows,
    size_t dynamic_smem_bytes) {
    int device = 0;
    cudaDeviceProp prop{};
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    TORCH_CHECK(
        static_cast<int64_t>(dynamic_smem_bytes) <= static_cast<int64_t>(prop.sharedMemPerBlockOptin),
        "Requested dynamic shared memory exceeds device opt-in limit");
    if (dynamic_smem_bytes > 0) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dynamic_smem_bytes)));
    }
    cudaFuncAttributes attr{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    int active_blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, kernel, threads, dynamic_smem_bytes));
    return {
        static_cast<int64_t>(threads),
        static_cast<int64_t>(tile_rows),
        static_cast<int64_t>(attr.numRegs),
        static_cast<int64_t>(attr.sharedSizeBytes),
        static_cast<int64_t>(dynamic_smem_bytes),
        static_cast<int64_t>(attr.sharedSizeBytes + dynamic_smem_bytes),
        static_cast<int64_t>(attr.localSizeBytes),
        static_cast<int64_t>(attr.maxThreadsPerBlock),
        static_cast<int64_t>(active_blocks),
    };
}

}  // namespace

// ===========================================================================
// KIND 1: E-D3DGS Fused v2 (single-kernel dual-branch, PTX cp.async)
// ===========================================================================
#if GSPLAT_DM_KIND == 1

#include "deform_ed3dgs_device.cuh"

namespace {

constexpr int kTileRows = GSPLAT_DM_TILE_ROWS;
constexpr int kThreads = gsplat_ed3dgs::kThreadsV2;
constexpr size_t kScratchBytes = sizeof(gsplat_ed3dgs::ED3DGSScratchV2<kTileRows>);

__global__ __launch_bounds__(kThreads) void ed3dgs_fused_v2_kernel(gsplat_ed3dgs::ED3DGSParams p) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& scratch = *reinterpret_cast<gsplat_ed3dgs::ED3DGSScratchV2<kTileRows>*>(storage);
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kThreads> sync{};
    gsplat_ed3dgs::ed3dgs_v2_tile_device<kTileRows>(
        p, scratch, static_cast<int>(blockIdx.x) * kTileRows, threadIdx.x, sync);
}

void ensure_smem_optin_v2() {
    static bool configured = false;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            ed3dgs_fused_v2_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kScratchBytes)));
        configured = true;
    }
}

}  // namespace

std::vector<Tensor> deform_model_forward(const std::vector<Tensor>& inputs) {
    // Expected inputs (12 tensors):
    // [0..4]: base pts[N,3], scales[N,3], rotations[N,4], opacity[N,1], sh[N,48] (FP32)
    // [5]: embeddings [N,32] FP32
    // [6]: backbone_w_gauss_t [2,32,128] FP32
    // [7]: first_w_fp16 [2,5,128,128] FP16
    // [8]: first_b [2,5,128] FP32
    // [9]: packed_tail_w_fp16 [2,112,128] FP16
    // [10]: tail_b_cat [2,59] FP32
    // [11]: frame_bias [2,128] FP32
    TORCH_CHECK(!at::GradMode::is_enabled(), "ed3dgs_fused_v2 is inference-only");
    TORCH_CHECK(inputs.size() == 12, "ed3dgs_fused_v2 expects 12 input tensors");
    const auto device = inputs[5].device();
    c10::cuda::CUDAGuard guard(device);
    const int64_t n = inputs[5].size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX, "invalid Gaussian count");

    check_tensor(inputs[0], {n, 3}, at::kFloat, device, "base_pts");
    check_tensor(inputs[1], {n, 3}, at::kFloat, device, "base_scales");
    check_tensor(inputs[2], {n, 4}, at::kFloat, device, "base_rotations");
    check_tensor(inputs[3], {n, 1}, at::kFloat, device, "base_opacity");
    check_tensor(inputs[4], {n, 48}, at::kFloat, device, "base_sh");
    check_tensor(inputs[5], {n, 32}, at::kFloat, device, "embeddings");
    check_tensor(inputs[6], {2, 32, 128}, at::kFloat, device, "backbone_w_t");
    check_tensor(inputs[7], {2, 5, 128, 128}, at::kHalf, device, "first_w_fp16");
    check_tensor(inputs[8], {2, 5, 128}, at::kFloat, device, "first_b");
    check_tensor(inputs[9], {2, 112, 128}, at::kHalf, device, "packed_tail_w_fp16");
    check_tensor(inputs[10], {2, 59}, at::kFloat, device, "tail_b_cat");
    check_tensor(inputs[11], {2, 128}, at::kFloat, device, "frame_bias");

    std::vector<Tensor> outputs;
    outputs.reserve(5);
    gsplat_ed3dgs::ED3DGSParams p{};
    for (int i = 0; i < 5; ++i) {
        outputs.push_back(at::empty_like(inputs[i]));
        p.base[i] = inputs[i].data_ptr<float>();
        p.output[i] = outputs[i].data_ptr<float>();
    }
    p.embeddings = inputs[5].data_ptr<float>();
    p.backbone = inputs[6].data_ptr<float>();
    p.first = reinterpret_cast<const half*>(inputs[7].data_ptr<at::Half>());
    p.first_bias = inputs[8].data_ptr<float>();
    p.tail = reinterpret_cast<const half*>(inputs[9].data_ptr<at::Half>());
    p.tail_bias = inputs[10].data_ptr<float>();
    p.frame_bias = inputs[11].data_ptr<float>();
    p.rows = static_cast<int>(n);

    ensure_smem_optin_v2();
    const int grid = (p.rows + kTileRows - 1) / kTileRows;
    ed3dgs_fused_v2_kernel<<<grid, kThreads, kScratchBytes, c10::cuda::getCurrentCUDAStream()>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return outputs;
}

std::vector<int64_t> deform_model_resources() {
    return query_kernel_resources(
        reinterpret_cast<const void*>(ed3dgs_fused_v2_kernel), kThreads, kTileRows, kScratchBytes);
}

// ===========================================================================
// KIND 2: E-D3DGS Fused v8_split (2x deform_mlp_v8 + coalesced residual/activate)
// ===========================================================================
#elif GSPLAT_DM_KIND == 2

#include "deform_mlp_v8_device.cuh"
#include "deform_ed3dgs_device.cuh"

namespace {

constexpr int kTileRows = GSPLAT_DM_TILE_ROWS;
constexpr int kDeformWarps = GSPLAT_DM_DEFORM_WARPS;
constexpr int kDeformThreads = kDeformWarps * 32;
constexpr int kMergeThreads = 256;

constexpr gsplat_v8::BackbonePrecision kBackbonePrec =
    (GSPLAT_DM_BACKBONE_PREC == 0)
        ? gsplat_v8::BackbonePrecision::kFp32
        : ((GSPLAT_DM_BACKBONE_PREC == 1) ? gsplat_v8::BackbonePrecision::kFp16
                                          : gsplat_v8::BackbonePrecision::kBf16);

constexpr gsplat_v8::DeformCoopMode kCoopMode =
    (GSPLAT_DM_DEFORM_COOP_MODE == 1) ? gsplat_v8::DeformCoopMode::kColSplit
                                      : gsplat_v8::DeformCoopMode::kRowSplit;

__global__ __launch_bounds__(kDeformThreads) void ed3dgs_v8_branch_kernel(
    gsplat_v8::DeformMlpV8Params p) {
    __shared__ gsplat_v8::DeformScratchV8<kTileRows, kTileRows> scratch;
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kDeformThreads> sync{};
    gsplat_v8::deform_mlp_v8_tile_device<
        kTileRows, kBackbonePrec, true, kTileRows, kDeformWarps, kCoopMode>(
        p, scratch, static_cast<int>(blockIdx.x), threadIdx.x, sync);
}

__global__ __launch_bounds__(kMergeThreads) void ed3dgs_residual_activate_kernel(
    gsplat_ed3dgs::ED3DGSMergeParams p) {
    gsplat_ed3dgs::ed3dgs_residual_activate_block_device(
        p, static_cast<int>(blockIdx.x) * kMergeThreads, threadIdx.x, kMergeThreads);
}

}  // namespace

std::vector<Tensor> deform_model_forward(const std::vector<Tensor>& inputs) {
    // Expected inputs (13 tensors):
    // [0..4]: base pts[N,3], scales[N,3], rotations[N,4], opacity[N,1], sh[N,48] (FP32)
    // [5]: embeddings [N,32] FP32
    // [6]: backbone_w_gauss_t_fp32 [2,32,128] FP32
    // [7]: backbone_w_gauss_fp16 [2,128,32] FP16
    // [8]: frame_bias [2,128] FP32
    // [9]: first_w_fp16 [2,5,128,128] FP16
    // [10]: first_b [2,5,128] FP32
    // [11]: packed_tail_w_fp16 [2,112,128] FP16
    // [12]: tail_b_cat [2,59] FP32
    TORCH_CHECK(!at::GradMode::is_enabled(), "ed3dgs_fused_v8_split is inference-only");
    TORCH_CHECK(inputs.size() == 13, "ed3dgs_fused_v8_split expects 13 input tensors");
    const auto device = inputs[5].device();
    c10::cuda::CUDAGuard guard(device);
    const int64_t n = inputs[5].size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX, "invalid Gaussian count");

    check_tensor(inputs[0], {n, 3}, at::kFloat, device, "base_pts");
    check_tensor(inputs[1], {n, 3}, at::kFloat, device, "base_scales");
    check_tensor(inputs[2], {n, 4}, at::kFloat, device, "base_rotations");
    check_tensor(inputs[3], {n, 1}, at::kFloat, device, "base_opacity");
    check_tensor(inputs[4], {n, 48}, at::kFloat, device, "base_sh");
    check_tensor(inputs[5], {n, 32}, at::kFloat, device, "embeddings");
    check_tensor(inputs[6], {2, 32, 128}, at::kFloat, device, "backbone_w_t_fp32");
    check_tensor(inputs[7], {2, 128, 32}, at::kHalf, device, "backbone_w_fp16");
    check_tensor(inputs[8], {2, 128}, at::kFloat, device, "frame_bias");
    check_tensor(inputs[9], {2, 5, 128, 128}, at::kHalf, device, "first_w_fp16");
    check_tensor(inputs[10], {2, 5, 128}, at::kFloat, device, "first_b");
    check_tensor(inputs[11], {2, 112, 128}, at::kHalf, device, "packed_tail_w_fp16");
    check_tensor(inputs[12], {2, 59}, at::kFloat, device, "tail_b_cat");

    std::vector<Tensor> delta_c(5), delta_f(5), outputs(5);
    for (int i = 0; i < 5; ++i) {
        delta_c[i] = at::empty_like(inputs[i]);
        delta_f[i] = at::empty_like(inputs[i]);
        outputs[i] = at::empty_like(inputs[i]);
    }

    auto stream = c10::cuda::getCurrentCUDAStream();
    const int grid = (static_cast<int>(n) + kTileRows - 1) / kTileRows;

    for (int b = 0; b < 2; ++b) {
        gsplat_v8::DeformMlpV8Params dp{};
        dp.features = inputs[5].data_ptr<float>();
        dp.backbone_weight_f32 = inputs[6].data_ptr<float>() + b * 32 * 128;
        dp.backbone_weight_lowp =
            reinterpret_cast<const half*>(inputs[7].data_ptr<at::Half>()) + b * 128 * 32;
        dp.backbone_bias = inputs[8].data_ptr<float>() + b * 128;
        dp.first_weights =
            reinterpret_cast<const half*>(inputs[9].data_ptr<at::Half>()) + b * 5 * 128 * 128;
        dp.first_biases = inputs[10].data_ptr<float>() + b * 5 * 128;
        dp.packed_tail_weights =
            reinterpret_cast<const half*>(inputs[11].data_ptr<at::Half>()) + b * 112 * 128;
        dp.tail_biases = inputs[12].data_ptr<float>() + b * 59;
        auto& dst = (b == 0) ? delta_c : delta_f;
        for (int h = 0; h < 5; ++h) {
            dp.outputs[h] = dst[h].data_ptr<float>();
        }
        dp.rows = static_cast<int>(n);
        ed3dgs_v8_branch_kernel<<<grid, kDeformThreads, 0, stream>>>(dp);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    gsplat_ed3dgs::ED3DGSMergeParams mp{};
    for (int h = 0; h < 5; ++h) {
        mp.base[h] = inputs[h].data_ptr<float>();
        mp.delta_c[h] = delta_c[h].data_ptr<float>();
        mp.delta_f[h] = delta_f[h].data_ptr<float>();
        mp.output[h] = outputs[h].data_ptr<float>();
    }
    mp.rows = static_cast<int>(n);
    const int merge_grid = (static_cast<int>(n) + kMergeThreads - 1) / kMergeThreads;
    ed3dgs_residual_activate_kernel<<<merge_grid, kMergeThreads, 0, stream>>>(mp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return outputs;
}

std::vector<int64_t> deform_model_resources() {
    return query_kernel_resources(
        reinterpret_cast<const void*>(ed3dgs_v8_branch_kernel), kDeformThreads, kTileRows, 0);
}

// ===========================================================================
// KIND 3: Deformable-3D-Gaussians Decoupled Prefix Solo
// ===========================================================================
#elif GSPLAT_DM_KIND == 3

#include "deform_d3dgs_device.cuh"

namespace {

__global__ __launch_bounds__(256) void d3dgs_timenet_kernel(gsplat_d3dgs::D3DGSTimenetParams p) {
    __shared__ gsplat_d3dgs::D3DGSTimenetScratch scratch;
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, 256> sync{};
    gsplat_d3dgs::d3dgs_timenet_block_device(p, scratch, threadIdx.x, sync);
}

__global__ __launch_bounds__(gsplat_d3dgs::kPrefixThreads) void d3dgs_pe_pack_kernel(
    gsplat_d3dgs::D3DGSPEPackParams p) {
    __shared__ gsplat_d3dgs::D3DGSPrefixScratch scratch;
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, gsplat_d3dgs::kPrefixThreads> sync{};
    gsplat_d3dgs::d3dgs_pe_pack_tile_device(
        p, scratch, static_cast<int>(blockIdx.x) * gsplat_d3dgs::kPrefixTileRows, threadIdx.x, sync);
}

}  // namespace

std::vector<Tensor> deform_model_forward(const std::vector<Tensor>& inputs) {
    // Expected inputs (6 tensors):
    // [0]: xyz [N, 3] FP32
    // [1]: timestamp [1] FP32
    // [2]: timenet_w0 [256, 13] FP32
    // [3]: timenet_b0 [256] FP32
    // [4]: timenet_w1 [30, 256] FP32
    // [5]: timenet_b1 [30] FP32
    TORCH_CHECK(!at::GradMode::is_enabled(), "d3dgs_prefix_solo is inference-only");
    TORCH_CHECK(inputs.size() == 6, "d3dgs_prefix_solo expects 6 input tensors");
    const auto device = inputs[0].device();
    c10::cuda::CUDAGuard guard(device);
    const int64_t n = inputs[0].size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX, "invalid Gaussian count");

    check_tensor(inputs[0], {n, 3}, at::kFloat, device, "xyz");
    check_tensor(inputs[1], {1}, at::kFloat, device, "timestamp");
    check_tensor(inputs[2], {256, 13}, at::kFloat, device, "timenet_w0");
    check_tensor(inputs[3], {256}, at::kFloat, device, "timenet_b0");
    check_tensor(inputs[4], {30, 256}, at::kFloat, device, "timenet_w1");
    check_tensor(inputs[5], {30}, at::kFloat, device, "timenet_b1");

    auto t_emb = at::empty({30}, inputs[0].options().dtype(at::kFloat));
    auto features_out = at::empty({n, gsplat_d3dgs::kFeaturePadDim}, inputs[0].options().dtype(at::kHalf));
    auto stream = c10::cuda::getCurrentCUDAStream();

    gsplat_d3dgs::D3DGSTimenetParams tp{
        inputs[1].data_ptr<float>(),
        inputs[2].data_ptr<float>(),
        inputs[3].data_ptr<float>(),
        inputs[4].data_ptr<float>(),
        inputs[5].data_ptr<float>(),
        t_emb.data_ptr<float>(),
    };
    d3dgs_timenet_kernel<<<1, 256, 0, stream>>>(tp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    gsplat_d3dgs::D3DGSPEPackParams pp{
        inputs[0].data_ptr<float>(),
        t_emb.data_ptr<float>(),
        reinterpret_cast<half*>(features_out.data_ptr<at::Half>()),
        static_cast<int>(n),
    };
    const int grid = (static_cast<int>(n) + gsplat_d3dgs::kPrefixTileRows - 1) /
                     gsplat_d3dgs::kPrefixTileRows;
    d3dgs_pe_pack_kernel<<<grid, gsplat_d3dgs::kPrefixThreads, 0, stream>>>(pp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {features_out};
}

std::vector<int64_t> deform_model_resources() {
    return query_kernel_resources(
        reinterpret_cast<const void*>(d3dgs_pe_pack_kernel),
        gsplat_d3dgs::kPrefixThreads,
        gsplat_d3dgs::kPrefixTileRows,
        0);
}

// ===========================================================================
// KIND 4: Deformable-3D-Gaussians Fused Upstream (MlpScratch + WMMA)
// ===========================================================================
#elif GSPLAT_DM_KIND == 4

#include "deform_d3dgs_device.cuh"

namespace {

constexpr int kTileRows = GSPLAT_DM_TILE_ROWS;
constexpr int kThreads = GSPLAT_DM_THREADS;
constexpr size_t kScratchBytes = sizeof(gsplat_d3dgs::D3DGSUpstreamScratch<kTileRows>);

__global__ __launch_bounds__(kThreads) void d3dgs_fused_upstream_kernel(
    gsplat_d3dgs::D3DGSUpstreamParams p) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& scratch = *reinterpret_cast<gsplat_d3dgs::D3DGSUpstreamScratch<kTileRows>*>(storage);
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kThreads> sync{};
    gsplat_d3dgs::d3dgs_upstream_tile_device<kTileRows, kThreads>(
        p, scratch, static_cast<int>(blockIdx.x) * kTileRows, threadIdx.x, sync);
}

void ensure_smem_optin_d3dgs_upstream() {
    static bool configured = false;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            d3dgs_fused_upstream_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kScratchBytes)));
        configured = true;
    }
}

}  // namespace

std::vector<Tensor> deform_model_forward(const std::vector<Tensor>& inputs) {
    // Expected inputs (3 tensors):
    // [0]: features_fp16_pad96 [N, 96] FP16
    // [1]: packed_half_weights [512000] FP16
    // [2]: packed_biases [2058] FP32
    TORCH_CHECK(!at::GradMode::is_enabled(), "d3dgs_fused_upstream is inference-only");
    TORCH_CHECK(inputs.size() == 3, "d3dgs_fused_upstream expects 3 input tensors");
    const auto device = inputs[0].device();
    c10::cuda::CUDAGuard guard(device);
    const int64_t n = inputs[0].size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX, "invalid Gaussian count");

    constexpr int64_t kExpectedWeights = 2 * 96 * 256 + 7 * 256 * 256 + 16 * 256;
    constexpr int64_t kExpectedBiases = 8 * 256 + 10;

    check_tensor(inputs[0], {n, 96}, at::kHalf, device, "features_fp16_pad96");
    check_tensor(inputs[1], {kExpectedWeights}, at::kHalf, device, "packed_half_weights");
    check_tensor(inputs[2], {kExpectedBiases}, at::kFloat, device, "packed_biases");

    auto opts = inputs[0].options().dtype(at::kFloat);
    auto d_xyz = at::empty({n, 3}, opts);
    auto d_rot = at::empty({n, 4}, opts);
    auto d_scale = at::empty({n, 3}, opts);

    gsplat_d3dgs::D3DGSUpstreamParams p{
        reinterpret_cast<const half*>(inputs[0].data_ptr<at::Half>()),
        reinterpret_cast<const half*>(inputs[1].data_ptr<at::Half>()),
        inputs[2].data_ptr<float>(),
        d_xyz.data_ptr<float>(),
        d_rot.data_ptr<float>(),
        d_scale.data_ptr<float>(),
        static_cast<int>(n),
    };

    ensure_smem_optin_d3dgs_upstream();
    const int grid = (p.rows + kTileRows - 1) / kTileRows;
    d3dgs_fused_upstream_kernel<<<grid, kThreads, kScratchBytes, c10::cuda::getCurrentCUDAStream()>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_xyz, d_rot, d_scale};
}

std::vector<int64_t> deform_model_resources() {
    return query_kernel_resources(
        reinterpret_cast<const void*>(d3dgs_fused_upstream_kernel), kThreads, kTileRows, kScratchBytes);
}


// ===========================================================================
// KIND 5: Deformable-3D-Gaussians Compact & Segmented v8 Fused MLP
// ===========================================================================
#elif GSPLAT_DM_KIND == 5

#include "deform_d3dgs_device.cuh"

namespace {

constexpr int kTileRows = GSPLAT_DM_TILE_ROWS;
constexpr int kDeformWarps = GSPLAT_DM_DEFORM_WARPS;
constexpr int kThreads = kDeformWarps * 32;
[[maybe_unused]] constexpr int kSplitLayer = GSPLAT_DM_SPLIT_LAYER;
constexpr size_t kScratchBytes = sizeof(gsplat_d3dgs::D3DGSV8Scratch<kTileRows>);

#if GSPLAT_DM_SPLIT_LAYER == 0

__global__ __launch_bounds__(kThreads) void d3dgs_fused_v8_full_kernel(
    gsplat_d3dgs::D3DGSV8Params p) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& scratch = *reinterpret_cast<gsplat_d3dgs::D3DGSV8Scratch<kTileRows>*>(storage);
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kThreads> sync{};
    gsplat_d3dgs::d3dgs_v8_segment_tile_device<kTileRows, kDeformWarps, 0, gsplat_d3dgs::kDepth>(
        p, scratch, static_cast<int>(blockIdx.x) * kTileRows, threadIdx.x, sync);
}

void ensure_smem_optin_d3dgs_v8() {
    static bool configured = false;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            d3dgs_fused_v8_full_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kScratchBytes)));
        configured = true;
    }
}

#else

__global__ __launch_bounds__(kThreads) void d3dgs_fused_v8_seg1_kernel(
    gsplat_d3dgs::D3DGSV8Params p) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& scratch = *reinterpret_cast<gsplat_d3dgs::D3DGSV8Scratch<kTileRows>*>(storage);
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kThreads> sync{};
    gsplat_d3dgs::d3dgs_v8_segment_tile_device<kTileRows, kDeformWarps, 0, kSplitLayer>(
        p, scratch, static_cast<int>(blockIdx.x) * kTileRows, threadIdx.x, sync);
}

__global__ __launch_bounds__(kThreads) void d3dgs_fused_v8_seg2_kernel(
    gsplat_d3dgs::D3DGSV8Params p) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& scratch = *reinterpret_cast<gsplat_d3dgs::D3DGSV8Scratch<kTileRows>*>(storage);
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kThreads> sync{};
    gsplat_d3dgs::d3dgs_v8_segment_tile_device<kTileRows, kDeformWarps, kSplitLayer, gsplat_d3dgs::kDepth>(
        p, scratch, static_cast<int>(blockIdx.x) * kTileRows, threadIdx.x, sync);
}

void ensure_smem_optin_d3dgs_v8() {
    static bool configured = false;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            d3dgs_fused_v8_seg1_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kScratchBytes)));
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            d3dgs_fused_v8_seg2_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kScratchBytes)));
        configured = true;
    }
}

#endif

}  // namespace

std::vector<Tensor> deform_model_forward(const std::vector<Tensor>& inputs) {
    TORCH_CHECK(!at::GradMode::is_enabled(), "d3dgs_fused_v8 is inference-only");
    TORCH_CHECK(inputs.size() == 3, "d3dgs_fused_v8 expects 3 input tensors");
    const auto device = inputs[0].device();
    c10::cuda::CUDAGuard guard(device);
    const int64_t n = inputs[0].size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX, "invalid Gaussian count");

    constexpr int64_t kExpectedWeights = 2 * 96 * 256 + 7 * 256 * 256 + 16 * 256;
    constexpr int64_t kExpectedBiases = 8 * 256 + 10;

    check_tensor(inputs[0], {n, 96}, at::kHalf, device, "features_fp16_pad96");
    check_tensor(inputs[1], {kExpectedWeights}, at::kHalf, device, "packed_half_weights");
    check_tensor(inputs[2], {kExpectedBiases}, at::kFloat, device, "packed_biases");

    auto opts_f32 = inputs[0].options().dtype(at::kFloat);
    auto d_xyz = at::empty({n, 3}, opts_f32);
    auto d_rot = at::empty({n, 4}, opts_f32);
    auto d_scale = at::empty({n, 3}, opts_f32);

    ensure_smem_optin_d3dgs_v8();
    const int grid = (static_cast<int>(n) + kTileRows - 1) / kTileRows;
    auto stream = c10::cuda::getCurrentCUDAStream();

#if GSPLAT_DM_SPLIT_LAYER == 0
    gsplat_d3dgs::D3DGSV8Params p{
        reinterpret_cast<const half*>(inputs[0].data_ptr<at::Half>()),
        nullptr,
        nullptr,
        reinterpret_cast<const half*>(inputs[1].data_ptr<at::Half>()),
        inputs[2].data_ptr<float>(),
        d_xyz.data_ptr<float>(),
        d_rot.data_ptr<float>(),
        d_scale.data_ptr<float>(),
        static_cast<int>(n),
    };
    d3dgs_fused_v8_full_kernel<<<grid, kThreads, kScratchBytes, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
    auto act_mid = at::empty({n, gsplat_d3dgs::kWidth}, inputs[0].options().dtype(at::kHalf));
    gsplat_d3dgs::D3DGSV8Params p1{
        reinterpret_cast<const half*>(inputs[0].data_ptr<at::Half>()),
        nullptr,
        reinterpret_cast<half*>(act_mid.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(inputs[1].data_ptr<at::Half>()),
        inputs[2].data_ptr<float>(),
        nullptr,
        nullptr,
        nullptr,
        static_cast<int>(n),
    };
    d3dgs_fused_v8_seg1_kernel<<<grid, kThreads, kScratchBytes, stream>>>(p1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    gsplat_d3dgs::D3DGSV8Params p2{
        reinterpret_cast<const half*>(inputs[0].data_ptr<at::Half>()),
        reinterpret_cast<const half*>(act_mid.data_ptr<at::Half>()),
        nullptr,
        reinterpret_cast<const half*>(inputs[1].data_ptr<at::Half>()),
        inputs[2].data_ptr<float>(),
        d_xyz.data_ptr<float>(),
        d_rot.data_ptr<float>(),
        d_scale.data_ptr<float>(),
        static_cast<int>(n),
    };
    d3dgs_fused_v8_seg2_kernel<<<grid, kThreads, kScratchBytes, stream>>>(p2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
    return {d_xyz, d_rot, d_scale};
}

std::vector<int64_t> deform_model_resources() {
#if GSPLAT_DM_SPLIT_LAYER == 0
    return query_kernel_resources(
        reinterpret_cast<const void*>(d3dgs_fused_v8_full_kernel), kThreads, kTileRows, kScratchBytes);
#else
    return query_kernel_resources(
        reinterpret_cast<const void*>(d3dgs_fused_v8_seg2_kernel), kThreads, kTileRows, kScratchBytes);
#endif
}

// ===========================================================================
// KIND 6: E-D3DGS Fused v8_dual (Persistent Solo + FP32 Per-CTA L2 Scratch)
// ===========================================================================
#elif GSPLAT_DM_KIND == 6

#include "coloc_persistent_shell.cuh"
#include "deform_ed3dgs_device.cuh"

namespace {

constexpr int kTileRows = GSPLAT_DM_TILE_ROWS;
constexpr int kDeformWarps = GSPLAT_DM_DEFORM_WARPS;
constexpr int kDeformThreads = kDeformWarps * 32;

constexpr gsplat_v8::BackbonePrecision kBackbonePrec =
    (GSPLAT_DM_BACKBONE_PREC == 0)
        ? gsplat_v8::BackbonePrecision::kFp32
        : ((GSPLAT_DM_BACKBONE_PREC == 1) ? gsplat_v8::BackbonePrecision::kFp16
                                          : gsplat_v8::BackbonePrecision::kBf16);

constexpr gsplat_v8::DeformCoopMode kCoopMode =
    (GSPLAT_DM_DEFORM_COOP_MODE == 1) ? gsplat_v8::DeformCoopMode::kColSplit
                                      : gsplat_v8::DeformCoopMode::kRowSplit;

#if GSPLAT_DM_MIN_BLOCKS > 0
__global__ __launch_bounds__(kDeformThreads, GSPLAT_DM_MIN_BLOCKS) void ed3dgs_dual_v8_solo_kernel(
#else
__global__ __launch_bounds__(kDeformThreads) void ed3dgs_dual_v8_solo_kernel(
#endif
    const __grid_constant__ gsplat_ed3dgs::Ed3dgsDualV8Params p,
    int* cursor_ptr,
    int* done_tiles_ptr) {
    __shared__ gsplat_v8::DeformScratchV8<kTileRows, kTileRows> scratch;
    __shared__ int shared_tile;
    const gsplat_v8::NamedBarrierSync<gsplat_v8::kDeformBarId, kDeformThreads> sync{};
    gsplat_ed3dgs::ed3dgs_dual_v8_persistent_solo_device<
        kTileRows, kBackbonePrec, kDeformWarps, kCoopMode>(
        p, scratch, shared_tile, cursor_ptr, done_tiles_ptr,
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x), sync);
}

int default_dual_solo_blocks(const at::Device& device) {
    static std::mutex mu;
    static std::unordered_map<int, int> cache;
    const int dev_idx = device.index();
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(dev_idx);
    if (it == cache.end()) {
        const int blocks = gsplat_coloc::default_persistent_blocks_for(
            reinterpret_cast<const void*>(ed3dgs_dual_v8_solo_kernel),
            kDeformThreads, 0, dev_idx);
        it = cache.emplace(dev_idx, blocks).first;
    }
    return it->second;
}

gsplat_coloc::PerDeviceColocWorkspace& dual_solo_workspace() {
    static gsplat_coloc::PerDeviceColocWorkspace ws;
    return ws;
}

}  // namespace

std::vector<Tensor> deform_model_forward(const std::vector<Tensor>& inputs) {
    TORCH_CHECK(!at::GradMode::is_enabled(), "ed3dgs_fused_v8_dual is inference-only");
    TORCH_CHECK(inputs.size() == 13, "ed3dgs_fused_v8_dual expects 13 input tensors");
    const auto device = inputs[5].device();
    c10::cuda::CUDAGuard guard(device);
    const int64_t n = inputs[5].size(0);
    TORCH_CHECK(n > 0 && n <= INT_MAX, "invalid Gaussian count");

    check_tensor(inputs[0], {n, 3}, at::kFloat, device, "base_pts");
    check_tensor(inputs[1], {n, 3}, at::kFloat, device, "base_scales");
    check_tensor(inputs[2], {n, 4}, at::kFloat, device, "base_rotations");
    check_tensor(inputs[3], {n, 1}, at::kFloat, device, "base_opacity");
    check_tensor(inputs[4], {n, 48}, at::kFloat, device, "base_sh");
    check_tensor(inputs[5], {n, 32}, at::kFloat, device, "embeddings");
    check_tensor(inputs[6], {2, 32, 128}, at::kFloat, device, "backbone_w_t_fp32");
    check_tensor(inputs[7], {2, 128, 32}, at::kHalf, device, "backbone_w_fp16");
    check_tensor(inputs[8], {2, 128}, at::kFloat, device, "frame_bias");
    check_tensor(inputs[9], {2, 5, 128, 128}, at::kHalf, device, "first_w_fp16");
    check_tensor(inputs[10], {2, 5, 128}, at::kFloat, device, "first_b");
    check_tensor(inputs[11], {2, 112, 128}, at::kHalf, device, "packed_tail_w_fp16");
    check_tensor(inputs[12], {2, 59}, at::kFloat, device, "tail_b_cat");

    std::vector<Tensor> outputs;
    outputs.reserve(5);
    gsplat_ed3dgs::Ed3dgsDualV8Params p{};
    for (int i = 0; i < gsplat_v8::kActiveHeads; ++i) {
        outputs.push_back(at::empty_like(inputs[i]));
        p.base[i] = inputs[i].data_ptr<float>();
        p.output[i] = outputs[i].data_ptr<float>();
    }
    p.embeddings = inputs[5].data_ptr<float>();
    p.backbone_w_f32 = inputs[6].data_ptr<float>();
    p.backbone_w_lowp = inputs[7].data_ptr<at::Half>();
    p.frame_bias = inputs[8].data_ptr<float>();
    p.first_weights = reinterpret_cast<const half*>(inputs[9].data_ptr<at::Half>());
    p.first_biases = inputs[10].data_ptr<float>();
    p.packed_tail_weights = reinterpret_cast<const half*>(inputs[11].data_ptr<at::Half>());
    p.tail_biases = inputs[12].data_ptr<float>();
    p.rows = static_cast<int>(n);

    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const int blocks = default_dual_solo_blocks(device);
    auto& ws = dual_solo_workspace();
    int* ctrl = ws.get_ctrl(device, stream);
    p.cta_scratch = ws.get_cta_scratch(
        device, stream, blocks, blocks, kTileRows, gsplat_v8::kDeformDualScratchStride);

    C10_CUDA_CHECK(cudaMemsetAsync(ctrl, 0, gsplat_coloc::kCtrlSlots * sizeof(int), stream));
    ed3dgs_dual_v8_solo_kernel<<<blocks, kDeformThreads, 0, stream>>>(
        p, &ctrl[gsplat_coloc::kCtrlDeformCursor], nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return outputs;
}

std::vector<int64_t> deform_model_resources() {
    return query_kernel_resources(
        reinterpret_cast<const void*>(ed3dgs_dual_v8_solo_kernel), kDeformThreads, kTileRows, 0);
}

#else
#error "Unsupported GSPLAT_DM_KIND"
#endif
