# 项目概览、脚本实现与运行方式

## 1. 项目目的与边界

`gsplat-ca-bench` 是从同级 `../4DGaussians` 仓库抽离出来的**独立 CUDA 算子微基准项目**，用于脱离完整 4DGS 渲染管线、数据集读取与 qualification profile 门控，直接对 `gsplat_ca`（`tensor_v7_ca` 系列）融合 kernel 开展单算子性能评测、数值一致性核验、warp 配比探索与 Nsight Compute (`ncu`) 剖析。

- **包含范围**：融合光栅化 + `device-v7` Tensor Core Deform MLP 内核源码、PyBind11 绑定、独立 JIT 加载器、输入快照抓取脚本与微基准脚本。
- **不包含范围**：4DGS 训练、HexPlane 采样/归约、CUDA Graph 双槽调度、通用图片/视频渲染与 qualification profile 封存。
- **运行时依赖边界**：
  - 执行 `bench.py`（读取已有 `.pt` 快照）**仅需 PyTorch（CUDA）与 `nvcc`**，不依赖 `4DGaussians`、`tacker_4dgs_head` 或 `gsplat`。
  - 执行 `dump_inputs.py`（抓取新快照）需要同级 `../4DGaussians` 源码、其已安装的 `gsplat` / `tacker_4dgs_head` 环境，以及可读的 4DGS checkpoint 与数据集。

## 2. 目录与核心文件

| 路径 | 职责 |
| --- | --- |
| `csrc/mixed_tensor_v7_ca.cu` | 融合 kernel（`gsplat` RGB+D 光栅化 + 下一帧 `device-v7` Tensor Core Deform MLP）及同源独立 `raster_forward` / `mlp_forward` 实现。 |
| `csrc/bindings_tensor_v7_ca.cpp` | PyBind11 绑定，导出 `forward`、`raster_forward`、`mlp_forward`、`resources`、`standalone_resources`。 |
| `csrc/include/deform_mlp_device.cuh` | 设备端 WMMA Deform MLP 实现（仅依赖 `<cuda_fp16.h>`、`<mma.h>`、`<stddef.h>`）。 |
| `csrc/LICENSE.gsplat` | 上游 `gsplat` 光栅化内核许可声明。 |
| `env.sh` | Thor (`sm_110`, CUDA 13.0) 运行环境脚本：默认复用 `../4DGaussians/.venv`，将 JIT 编译与缓存隔离在本仓库 `.cache/` 下。 |
| `loader.py` | Lazy JIT 编译加载器，根据 `variant` 拼接编译宏并缓存模块实例。 |
| `dump_inputs.py` | 从 `../4DGaussians` 抓取真实帧的 `raster` 与下一帧 `deform_features` 及打包后的 MLP 权重，保存为 `.pt` 快照。 |
| `bench.py` | 读取 `.pt` 快照，校验融合与独立算子的数值误差，并用 CUDA Event 统计中位数/均值/最值耗时。 |
| `inputs/` | 存放本地 `.pt` 输入快照（`.gitignore` 忽略 `inputs/*.pt`，不入库）。 |

## 3. 输入快照契约（`gsplat_ca_bench_snapshot_v1`）

`dump_inputs.py` 导出的 `.pt` 文件为 Python `dict`，包含：

- **元信息**：`schema`、`model`、`source`、`iteration`、`gaussians`（高斯点数 \(N\)）。
- **`mlp_weights`（全局共享，6 个 CPU Tensor）**：
  1. `backbone_weight`：`[32, 128]` (`fp32`)
  2. `backbone_bias`：`[128]` (`fp32`)
  3. `first_weights`：`[5, 128, 128]` (`fp16`)
  4. `first_biases`：`[5, 128]` (`fp32`)
  5. `packed_tail_weights`：`[112, 128]` (`fp16`，经 `pack_deform_tail_weights_v3` 重排)
  6. `tail_biases`：`[59]` (`fp32`)
- **`frames`（列表，每帧对应第 \(t\) 帧光栅化 + 第 \(t+1\) 帧形变特征）**：
  - 标量：`index`、`next_index`、`time`、`next_time`、`width`、`height`
  - `raster`（7 个 CPU Tensor，来自 `prepare_gsplat`）：
    1. `means`：`[1, N, 2]` (`fp32`)
    2. `conics`：`[1, N, 3]` (`fp32`)
    3. `colors`：`[1, N, 4]` (`fp32`，RGB + Depth)
    4. `opacity`：`[1, N]` (`fp32`)
    5. `offsets`：`[1, tile_h, tile_w]` (`int32`，每 16×16 tile 在 `ids` 中的偏移)
    6. `ids`：`[num_isects]` (`int32`，按 tile 与深度排序的高斯索引)
    7. `background`：`[1, 4]` (`fp32`)
  - `deform_features`：`[N, 32]` (`fp32`，第 `next_index` 帧的 HexPlane 特征)

## 4. 环境与典型运行方式（Thor）

执行任何 GPU 任务前，应先通过 `nvidia-smi` 确认目标 GPU 无其他计算进程占用。

```bash
cd /data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench
source env.sh
```

可通过环境变量覆盖默认行为：
- `GSPLAT_CA_BENCH_VENV`：指定其他 Python 虚拟环境路径（默认 `../4DGaussians/.venv`）。
- `TORCH_CUDA_ARCH_LIST`：目标架构（默认 `11.0`）。
- `MAX_JOBS`：并行编译线程数（默认 `3`）。

### 4.1 抓取输入快照

```bash
CUDA_VISIBLE_DEVICES=0 python -u dump_inputs.py \
  --model /data/gsplat-wide-thor-20261103/assets/4DGaussians-flame-steak/outputs/n3dv_flame_steak \
  --source /data/gsplat-wide-thor-20261103/assets/datasets/n3dv/flame_steak_4dgs_min \
  --iteration 14000 \
  --indices 0 12 24 36 48 \
  --output inputs/flame_steak_cam00_5f.pt
```

> 注意：`dump_inputs.py` 需要对每个 `idx` 同时读取 `idx + 1` 的下一帧相机，且当前 `flame_steak_4dgs_min` 测试集仅索引 `0`–`49` 图像可解码，因此传入的 `idx` 不应超过 `48`。

### 4.2 运行单算子微基准

```bash
CUDA_VISIBLE_DEVICES=0 python -u bench.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant tensor_v7_ca \
  --blocks 0 \
  --mode 2 \
  --candidate-aware \
  --warmup 10 \
  --iters 50 \
  --json-out .cache/bench_tensor_v7_ca.json
```

- 关闭 candidate-aware 配对做消融：将 `--candidate-aware` 改为 `--no-candidate-aware`。
- 切换 warp 配比变体：修改 `--variant`（可选值见 `docs/kernel-parameters.md`）。
