# gsplat-ca-bench

Standalone microbenchmark repository for the `gsplat_ca` (`tensor_v7_ca`) fused CUDA kernel extracted from `4DGaussians`.

## Layout

- `csrc/mixed_tensor_v7_ca.cu`: Fused `gsplat` rasterization + `device-v7` Tensor Core Deform MLP kernel, plus standalone `raster_forward` and `mlp_forward` kernels.
- `csrc/bindings_tensor_v7_ca.cpp`: PyBind11 entry points (`forward`, `raster_forward`, `mlp_forward`, `resources`, `standalone_resources`).
- `csrc/include/deform_mlp_device.cuh`: Device-side WMMA Deform MLP implementation.
- `loader.py`: Lazy JIT loader supporting `tensor_v7_ca` and wide warp-split variants.
- `dump_inputs.py`: Captures real `raster` + `mlp` input snapshots from the sibling `4DGaussians` repository.
- `bench.py`: Benchmarks `forward` vs `raster_forward + mlp_forward` on a captured `.pt` snapshot and checks numerical agreement.
- `env.sh`: Thor CUDA 13.0 / `sm_110` environment setup (reuses `../4DGaussians/.venv` by default).

## Usage on Thor

```bash
cd /data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench
source env.sh

# 1. Capture real input snapshots when ready:
CUDA_VISIBLE_DEVICES=0 python dump_inputs.py \
  --model /data/gsplat-wide-thor-20261103/assets/4DGaussians-flame-steak/outputs/n3dv_flame_steak \
  --source /data/gsplat-wide-thor-20261103/assets/datasets/n3dv/flame_steak_4dgs_min \
  --iteration 14000 \
  --indices 0 12 24 36 48 \
  --output inputs/flame_steak_cam00.pt

# 2. Run standalone kernel benchmark:
CUDA_VISIBLE_DEVICES=0 python bench.py \
  --input inputs/flame_steak_cam00.pt \
  --variant tensor_v7_ca
```
