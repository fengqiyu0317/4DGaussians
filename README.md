# gsplat-ca-bench

Standalone CUDA kernel & microbenchmark repository for **Dynamic 3D Gaussian Splatting** inference across **4DGaussians**, **E-D3DGS**, and **Deformable-3D-Gaussians (`D8/W256`)**, covering optimized standalone Rasterization, fused Deform MLPs, and same-SM heterogeneous **Deform + Raster Colocation**.

> **Quick Start & Integration**: For external end-to-end frame rendering integration, variant naming/parameter decoding, precision semantics, and curated high-performing kernel recommendations, start with [.agents/docs/integration-and-usage-guide.md](.agents/docs/integration-and-usage-guide.md) (full documentation index: [.agents/index.md](.agents/index.md)).

## Layout

### Core Contracts & Shared Infrastructure
- `csrc/include/fusion_contract.cuh`: Static named-barrier synchronization contract (`kRasterBarId`, `kDeformBarId`, `NamedBarrierSync`, `subgroup_popc`, `bar == 3`).
- `csrc/include/coloc_persistent_shell.cuh`: Shared 3-slot race-free adaptive early-stop protocol (`ctrl[0..2]`), subgroup-uniform cursor claim helpers, and high-water-mark `PerDeviceColocWorkspace` with `cudaStreamIsCapturing` guards.
- `csrc/include/raster_b32_device.cuh`: Shared compact small-batch (`BatchSize=32/64`) rasterizer with warp-level conservative ellipse culling (`__ballot_sync`) and `8R`/`4R` warp templates.

### Model Kernels (`4DGaussians` / `E-D3DGS` / `D3DGS`)
- **4DGaussians (`v8` + legacy `v7`)**:
  - `csrc/include/deform_mlp_v8_device.cuh`, `csrc/fused_v8_kernels.cu`, `csrc/bindings_v8.cpp`: Activation-stationary `M=16/32/64` Deform MLP (`FP32`/`FP16`/`BF16` backbone, 64-bit coalesced loads, `4D`/`8D` modes) + standalone & Static/Persistent Colocation shells.
  - `csrc/include/deform_mlp_device.cuh`, `csrc/mixed_tensor_v7_ca.cu`, `csrc/bindings_tensor_v7_ca.cpp`: Read-only legacy `tensor_v7_ca` baseline.
- **E-D3DGS & Deformable-3D-Gaussians (Solo Deform + Multi-Model Colocation)**:
  - `csrc/include/deform_ed3dgs_device.cuh`, `csrc/include/deform_d3dgs_device.cuh`, `csrc/deform_models_kernels.cu`, `csrc/bindings_deform_models.cpp`: Standalone fused Deform variants (`ed3dgs_fused_v8_dual_*`, `d3dgs_prefix_solo`, `d3dgs_fused_v8_*`, etc.).
  - `csrc/ed3dgs_coloc_v8_kernels.cu`, `csrc/bindings_ed3dgs_coloc.cpp`: E-D3DGS `v8_dual` + Raster `v8` Persistent Colocation kernels.
  - `csrc/d3dgs_coloc_v8_kernels.cu`, `csrc/bindings_d3dgs_coloc.cpp`: D3DGS `v8` (`4R+8D` col-split) + Raster `v8` Persistent Colocation kernels.

### Python Loader, Harness & Docs
- `loader.py`: Lazy JIT compiler exposing `load_extension()` (4DGS & shared Raster Solo), `load_deform_model_extension()` (E-D3DGS / D3DGS Solo Deform), and `load_coloc_extension()` (E-D3DGS / D3DGS Colocation).
- `dump_inputs.py` / `synthetic_deform_inputs.py`: Real 4DGS `.pt` snapshot capture and deterministic multi-model Deform input/reference builders aligned to real Gaussian count `N`.
- `bench.py` / `bench_deform_models.py` / `bench_coloc_multi_model.py`: Verification, Eager/CUDA Graph latency, `clock64()` overlap, and single-launch NVTX `ncu` harnesses.
- `env.sh`: Thor CUDA 13.0 / `sm_110` environment setup (isolates JIT build cache under `.cache/`).
- `.agents/index.md`: Index of all formal architecture docs, usage/integration guide, specs, and task records.

## Usage on Thor

```bash
cd /data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench
source env.sh

# 1. Benchmark 4DGaussians v8 Colocation (FP16 / FP32 lossless):
CUDA_VISIBLE_DEVICES=0 python bench.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant fused_v8_pers_r8_b64_m64_fp16_c4 \
  --ref-variant tensor_v7_ca_wide

# 2. Verify & benchmark E-D3DGS / D3DGS Colocation (5-frame CUDA Graph):
CUDA_VISIBLE_DEVICES=0 python bench_coloc_multi_model.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant ed3dgs_coloc_v8_r4_b32_m64_fp16_c6 \
  --verify --bench --profile-overlap --early-stop-configs 0:0,3:0

CUDA_VISIBLE_DEVICES=0 python bench_coloc_multi_model.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant d3dgs_coloc_v8_r4_b32_m64_d8c_c3 \
  --verify --bench --profile-overlap --early-stop-configs 0:0,3:0
```
