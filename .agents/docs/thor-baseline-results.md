# Thor (`sm_110`) 基线实验结果

记录日期：2026-11-24（Asia/Hong_Kong）。

## 1. 测试条件与适用范围

- **硬件与驱动**：NVIDIA Thor（`aarch64`，compute capability `11.0` / `sm_110`，Driver `580.00`，CUDA `13.0`）；未锁 GPU 频率；运行前经 `nvidia-smi` 确认无其他计算进程（仅桌面 Xorg/gnome 图形进程）。
- **软件栈**：`../4DGaussians/.venv`（Python `3.10.22`，PyTorch `2.12.0+cu130`）。
- **负载来源**：只读模型 `/data/gsplat-wide-thor-20261103/assets/4DGaussians-flame-steak/outputs/n3dv_flame_steak`（iteration `14000`，\(N = 111{,}525\) 高斯），数据集 `flame_steak_4dgs_min`（`cam00` 视角，`1352×1014` 分辨率，5,440 个 16×16 Raster tile，6,971 个 Deform tile）。
- **适用范围**：以下数据仅反映当前未锁频条件下 `flame_steak` 单视角 5 帧的观测结果，不直接推广至其他场景规模、分辨率或锁频正式评测。

## 2. 5 帧输入快照大小分析

快照文件：`inputs/flame_steak_cam00_5f.pt`（覆盖 `cam00` 索引 `0, 12, 24, 36, 48` 及各自下一帧特征）。

- **磁盘总大小**：`116.05 MiB`（`121,687,933` 字节）
- **全局共享 `mlp_weights`**（6 个张量）：`0.202 MiB`（`212,204` 字节）
- **平均单帧大小**：**`23.17 MiB / 帧`**（5 帧范围 `23.16–23.17 MiB`）

| 张量 | 形状 | 类型 | 单帧大小 | 占比 |
| --- | --- | --- | --- | --- |
| `deform_features` | `(111525, 32)` | `fp32` | `13.614 MiB` | 58.8% |
| `raster.ids`（约 `1.383M` 交集） | `(~1383600,)` | `int32` | `5.278 MiB` | 22.8% |
| `raster.colors`（RGB + Depth） | `(1, 111525, 4)` | `fp32` | `1.702 MiB` | 7.3% |
| `raster.conics` | `(1, 111525, 3)` | `fp32` | `1.276 MiB` | 5.5% |
| `raster.means` | `(1, 111525, 2)` | `fp32` | `0.851 MiB` | 3.7% |
| `raster.opacity` | `(1, 111525)` | `fp32` | `0.425 MiB` | 1.8% |
| `raster.offsets` + `background` | `(1, 64, 85)` + `(1, 4)` | `int32` / `fp32` | `0.021 MiB` | 0.1% |

按当前规模估算：50 帧快照约 `1.13 GiB`，300 帧快照约 `6.79 GiB`。

## 3. `tensor_v7_ca` 微基准结果

运行命令：

```bash
CUDA_VISIBLE_DEVICES=0 python -u bench.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant tensor_v7_ca \
  --warmup 10 --iters 50
```

### 3.1 编译后内核资源（`sm_110`）

| 内核 | Regs / Thread | Static Shared Mem | Block Threads | Active Blocks / SM |
| --- | --- | --- | --- | --- |
| Fused (`tensor_v7_ca`) | 40 | 22,124 B | 384 | 4 |
| Solo Raster | 37 | 7,168 B | 256 | 6 |
| Solo MLP | 44 | 14,952 B | 128 | 8 |

### 3.2 延迟与数值一致性（CUDA Event 中位数）

| 帧索引 | `fused` (`forward`) | `solo_raster` | `solo_mlp` | `solo` 之和 | 融合加速比 | `rgb_diff` | `mlp_diff` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `000` | 8.299 ms | 3.907 ms | 4.900 ms | 8.807 ms | 1.061× | `0.00e+00` | `0.00e+00` |
| `012` | 8.298 ms | 3.908 ms | 4.901 ms | 8.809 ms | 1.062× | `0.00e+00` | `0.00e+00` |
| `024` | 8.299 ms | 3.908 ms | 4.900 ms | 8.808 ms | 1.061× | `0.00e+00` | `0.00e+00` |
| `036` | 8.303 ms | 3.910 ms | 4.903 ms | 8.813 ms | 1.061× | `0.00e+00` | `0.00e+00` |
| `048` | 8.303 ms | 3.912 ms | 4.900 ms | 8.812 ms | 1.061× | `0.00e+00` | `0.00e+00` |

### 3.3 观察小结

- **数值一致性**：融合路径与同源独立算子（`raster_forward` + `mlp_forward`）在全部 5 帧上均达到 bit-exact 一致（误差 `0.00e+00`）。
- **纯算子融合收益**：在默认 `tensor_v7_ca`（8 Raster warps + 4 Deform warps，`blocks=0`，`candidate_aware=True`）下，融合耗时约 `8.30 ms`，相对 `solo_raster + solo_mlp`（约 `8.81 ms`）稳定提速 **1.061×**（节省约 `0.51 ms`）。
- **后续可探索方向**：扫描 `loader.py` 中的 `tensor_v7_ca_wide_*`（如 `r8_d8`、`r4_d8`、`r8_d8_reuse`、`r8_d8_lean`）配比、测试 `--no-candidate-aware` 消融，以及使用 `profile=True` 或 `ncu` 分析 SM 内子组重叠瓶颈。
