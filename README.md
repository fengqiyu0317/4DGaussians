# gsplat-ca-bench

Standalone microbenchmark repository for fused `gsplat` rasterization and Deform MLP CUDA kernels extracted from `4DGaussians`.

## Layout

### Legacy `tensor_v7_ca` Baseline
- `csrc/mixed_tensor_v7_ca.cu`: Fused `gsplat` rasterization + `device-v7` Tensor Core Deform MLP kernel, plus standalone `raster_forward` and `mlp_forward` kernels.
- `csrc/bindings_tensor_v7_ca.cpp`: PyBind11 entry points (`forward`, `raster_forward`, `mlp_forward`, `resources`, `standalone_resources`).
- `csrc/include/deform_mlp_device.cuh`: Legacy device-side WMMA Deform MLP implementation.

### Fusion-Ready `v8` Kernels
- `csrc/include/fusion_contract.cuh`: Static named-barrier synchronization contract (`kRasterBarId`, `kDeformBarId`, `NamedBarrierSync`, `subgroup_popc`).
- `csrc/include/deform_mlp_v8_device.cuh`: Activation-stationary large-row-block (`M=16/32/64`) Deform MLP with register-level weight reuse, multi-precision backbone (`FP32`/`FP16`/`BF16`), direct register tail epilogue, and cooperative 8-warp (`kRowSplit`/`kColSplit`) modes.
- `csrc/include/raster_b32_device.cuh`: Compact small-batch (`BatchSize=32/64`) rasterizer with warp-level conservative ellipse culling (`__ballot_sync`) and `8R`/`4R` warp templates.
- `csrc/fused_v8_kernels.cu`: Standalone and fused v8 kernel shells supporting static pairing, persistent dual-atomic-cursor scheduling, in-envelope isolation modes (`mode=0..5`), and `clock64()` overlap profiling.
- `csrc/bindings_v8.cpp`: PyBind11 entry points for v8 standalone and fused variants.

### Python Harness & Docs
- `loader.py`: Lazy JIT loader declaring legacy `tensor_v7_ca` and `v8` Deform/Raster/Fused variants.
- `dump_inputs.py`: Captures real `raster` + `mlp` input snapshots from the sibling `4DGaussians` repository.
- `bench.py`: Benchmarks fused vs standalone kernels on a captured `.pt` snapshot with numerical verification against optional reference variants.
- `env.sh`: Thor CUDA 13.0 / `sm_110` environment setup (reuses `../4DGaussians/.venv` by default).
- `.agents/index.md`: Index of architecture docs, attribution and optimization reports, specs, and task records.

## Usage on Thor

```bash
cd /data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench
source env.sh

# 1. Capture real input snapshots:
CUDA_VISIBLE_DEVICES=0 python dump_inputs.py \
  --model /data/gsplat-wide-thor-20261103/assets/4DGaussians-flame-steak/outputs/n3dv_flame_steak \
  --source /data/gsplat-wide-thor-20261103/assets/datasets/n3dv/flame_steak_4dgs_min \
  --iteration 14000 \
  --indices 0 12 24 36 48 \
  --output inputs/flame_steak_cam00_5f.pt

# 2. Benchmark legacy baseline:
CUDA_VISIBLE_DEVICES=0 python bench.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant tensor_v7_ca_wide

# 3. Benchmark v8 persistent fused kernels (FP16 / FP32 lossless):
CUDA_VISIBLE_DEVICES=0 python bench.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant fused_v8_pers_r8_b64_m64_fp16_c4 \
  --ref-variant tensor_v7_ca_wide

CUDA_VISIBLE_DEVICES=0 python bench.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant fused_v8_pers_r8_b32_m64_fp32_c4 \
  --ref-variant tensor_v7_ca_wide
```
