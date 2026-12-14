# 任务记录：多模型 Deform 计算流拓展与串行/融合瓶颈评估（E-D3DGS & Deformable-3D-Gaussians）

- **状态**：已完成（done — 全部 4 阶段已闭环，结果已整合进正式活文档）
- **关联 Spec**：[多模型 Deform 计算流拓展与串行/融合瓶颈评估 Spec](../specs/multi-model-deform-serial-vs-fused-eval.md)（已确认）
- **关联参考文档**：
  - [多模型 Deform 计算流程、基线结果、瓶颈分析与优化方案](../docs/deform-models-and-optimization.md)
  - [Rasterization 基线、瓶颈分析、优化方案与实测结果](../docs/raster-analysis-and-optimization.md)
  - [Deform + Raster Colocation 参数配置、硬件约束与优化准则](../docs/colocation-design-and-principles.md)
- **目标设备与路径**：`thor`（`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 commit `933f00a`）
- **产物目录**：`.cache/multi_model_eval/`
- **当前执行者与更新时间**：Antigravity，2026-12-06

## 1. 目标、范围与硬约束

- **已确认范围**：
  - `E-D3DGS`：Serial（`raw` / `prefix` / `merged_h1`，Eager + CUDA Graph）vs Fused（`ed3dgs_fused_v2` 含 `M` 扫描 + `ed3dgs_fused_v8_split`；暂不做 `ed3dgs_fused_v8_dual`）。
  - `Deformable-3D-Gaussians`（Blender `D8/W256`, `Input=93, Heads=10`）：独立 `prefix`、Serial（`mlp` / `mlp_nocat`，Eager + CUDA Graph）vs Fused（`d3dgs_fused_upstream` 含 `M × warps` 扫描 + 紧凑/可切段 `d3dgs_fused_v8<StartLayer, EndLayer>`；暂不做非 Blender 与 6-DoF）。
  - 输入规模默认严格读取 `inputs/flame_steak_cam00_5f.pt` 中的真实 \(N = 111{,}525\)，保留默认关闭的 `--num-gaussians` 覆写开关；权重与输入特征采用固定随机种子合成。
- **工程边界**：
  - 本阶段不实现 `Deform + Raster` Colocation 内核；
  - 不修改现有 4DGS v7/v8 核心文件与 `inputs/flame_steak_cam00_5f.pt`；
  - 新增融合设备函数严格遵守 `csrc/include/fusion_contract.cuh`（独立 `Scratch`、显式命名 barrier、禁用 `__syncthreads()`）；Thor 无独立 CUTLASS 头文件，异步双缓冲使用标准 SM80+ 内联 PTX `cp.async`。
  - 每次 GPU 计时或 `ncu`（`--clock-control none`）采集前用 `nvidia-smi` 确认设备空闲；每个算子先通过 FP32 参考数值校验。

## 2. 分阶段进度

1. **[done] 构建统一输入与 Serial 基线评测框架**：已完成 `synthetic_deform_inputs.py`、`bench_deform_models.py` Serial 路径，全量 9 组 Serial 变体 FP32 校验、Eager/CUDA Graph 延迟评测与 4 组代表 `ncu` 采集。
2. **[done] 接入 `E-D3DGS` 融合路径与对比归因**：已完成 `deform_ed3dgs_device.cuh`（`ed3dgs_fused_v2` `M ∈ {16, 32, 64}` PTX `cp.async` 双缓冲 + `ed3dgs_fused_v8_split` 4 组配置），完成全量精度/资源/延迟评测与 6 组代表 `ncu` 归因。
3. **[done] 接入 `Deformable-3D-Gaussians` 融合路径与对比归因**：
   - **[done] Part 1**：已完成 `d3dgs_prefix_solo` 与 `d3dgs_fused_upstream`（`M ∈ {16, 32, 64} × {4D, 8D}` 共 6 组）实现、精度/资源/延迟评测与 4 组代表 `ncu` 归因。
   - **[done] Part 2**：已完成紧凑重构 + 64-bit 合并加载 + `N=16` 双列分块 + 编译期分段 `<StartLayer, EndLayer>` 的 `d3dgs_fused_v8`（4 组全 8 层 + `4+4` / `2+6` 分段共 6 组），全部通过 FP32 精度、0 spill、`barriers == 3` 门禁及全量 6 组 `ncu` 剖析。
4. **[done] 综合对比报告与 Colocation 路线推演**：按新文档结构将三模型 Serial vs Fused 全量实测与基于资源守恒律的 Colocation 推演结论整合写入 `.agents/docs/deform-models-and-optimization.md`、`.agents/docs/colocation-design-and-principles.md` 与 `.agents/docs/repo-overview.md`，同步更新 Spec 与 `.agents/index.md`。

## 3. 已落实修改（均为 Thor 本地未提交改动）

- `synthetic_deform_inputs.py`（新增）：读取 `.pt` 中真实 \(N = 111{,}525\)，生成确定性合成输入、权重、融合打包缓冲（含 `packed_half_weights [512000]`、`packed_biases [2058]`）及纯 PyTorch FP32 参考实现。
- `csrc/include/deform_ed3dgs_device.cuh`（新增）：标准 SM80+ 内联 PTX `cp.async.cg.shared.global` 双缓冲 `ed3dgs_v2_tile_device<TileRows, SyncPolicy>`（严格满足 `fusion_contract.cuh`，`M=16` `Scratch == 18944 B`）及 `ed3dgs_residual_activate_block_device`（`float4` 合并访存 SH 残差激活核）。
- `csrc/include/deform_d3dgs_device.cuh`（新增）：`d3dgs_timenet_block_device` + `d3dgs_pe_pack_tile_device`（`sincosf` + `uint4` 合并写出 `[N, 96]` FP16）、复现上游 `MlpScratch` 的 `d3dgs_upstream_tile_device`，以及紧凑 ping-pong FP16 SMEM + 64-bit 合并加载 + `N=16` 双列分块 + L1 流式 `skip@4` + 寄存器直出头的 `d3dgs_v8_segment_tile_device<TileRows, DeformWarps, StartLayer, EndLayer>`。
- `csrc/deform_models_kernels.cu` & `csrc/bindings_deform_models.cpp`（新增）：编译期 `GSPLAT_DM_KIND` 1–5 薄内核入口（含 `GSPLAT_DM_SPLIT_LAYER` 分段实例化）、动态 SMEM opt-in 与统一 `forward()` / `resources()` 绑定。
- `loader.py`（增量更新）：新增 `ED3DGS_VARIANTS`（7 组）、`D3DGS_VARIANTS`（13 组：1 prefix + 6 upstream + 6 v8）与 `load_deform_model_extension()`，未修改既有 4DGS 变体表与 `load_extension()`。
- `bench_deform_models.py`（新增）：统一评测 Serial + Fused 路径、精度、资源与 `--ncu-single-launch`。
- `.agents/tasks/multi-model-deform-eval.md` 与 `.agents/index.md`（新增/更新）。
- 既有 4DGS 核心文件与 `inputs/flame_steak_cam00_5f.pt`：**零修改**（已通过 `bench.py --variant fused_v8_pers_r8_b64_m64_fp16_c4` 验证，全 5 帧 `rgb_diff = 0.00e+00`、`mlp_diff = 0.00e+00`、`median_fused = 3.4468 ms`）。

## 4. 实测验证摘要（Thor `sm_110`, \(N = 111{,}525\), `seed=42`, `warmup=10, iters=50`, 未锁频）

### 4.1 Step 1：Serial 基线延迟、精度与 `ncu`（产物：`step1_serial.json`、`ncu_step1/`）

| Variant | Precision | Eager (ms) | Graph (ms) | MaxAbs vs FP32 | RMSE vs FP32 | ncu Dur (ms) | SM% | Ten% | L1% (eq ms) | L2Hit% | Off-L2 Miss (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ed3dgs_serial_raw_fp32` | FP32 | 33.1929 | 32.4086 | `0.000e+00` | `0.000e+00` | — | — | — | — | — | — |
| `ed3dgs_serial_raw_fp16` | FP16 (FP32 acc) | 11.5455 | 11.3847 | `2.103e-04` | `2.756e-05` | — | — | — | — | — | — |
| `ed3dgs_serial_prefix_fp32` | FP32 | 25.8980 | 25.8851 | `2.384e-07` | `1.279e-08` | — | — | — | — | — | — |
| `ed3dgs_serial_prefix_fp16` | FP16 (FP32 acc) | 9.5866 | **9.0240** | `2.146e-04` | `2.758e-05` | 8.9156 | 19.30 | 6.47 | 29.72 (`2.650`) | 5.72 | **1789.7** |
| `ed3dgs_serial_merged_h1_fp16` | FP16 (FP32 acc) | 9.8256 | 9.8501 | `2.146e-04` | `2.758e-05` | 9.8451 | 17.47 | 5.85 | 26.95 (`2.653`) | 10.78 | 1660.3 |
| `d3dgs_serial_prefix_fp32` | FP32→FP16 | 4.5696 | 4.8607 | `9.668e-04` | `1.055e-04` | — | — | — | — | — | — |
| `d3dgs_serial_mlp_fp32` | FP32 | 38.8128 | 38.6453 | `0.000e+00` | `0.000e+00` | — | — | — | — | — | — |
| `d3dgs_serial_mlp_fp16` | FP16 (FP32 acc) | 12.2334 | 12.2019 | `9.071e-04` | `1.516e-04` | 12.0756 | 23.67 | 11.20 | 29.15 (`3.520`) | 27.51 | 1885.1 |
| `d3dgs_serial_mlp_nocat_fp16` | FP16 (FP32 acc) | 10.0700 | **10.0164** | `9.679e-04` | `1.575e-04` | 9.2208 | 15.72 | 6.29 | 17.44 (`1.608`) | 18.51 | **1847.6** |

### 4.2 Step 2 & Step 3 Part 1：Fused 延迟、资源与精度（产物：`step2_3_fused.json`、`build_logs/all_14_fused.log`）

全部 14 个变体均通过 `ptxas -v` 核验（所有含同步内核均严格满足 `barriers == 3`，`residual_activate` 为 `0` barriers）且全部通过 FP32 参考校验（无 NaN/Inf）：

| Variant | Prec | Eager (ms) | Graph (ms) | vs Best Serial | MaxAbs | RMSE | Regs | SMEM (B) | Loc (B) | CTA/SM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ed3dgs_fused_v2_m16` | FP16 WMMA | 5.9414 | 5.9338 | 1.52× | `3.506e-04` | `4.330e-05` | 40 | 18,944 | 8 | 8 |
| **`ed3dgs_fused_v2_m32`** | FP16 WMMA | 3.9209 | **3.9112** | **2.31×** | `3.506e-04` | `4.330e-05` | 48 | 37,888 | 0 | 6 |
| `ed3dgs_fused_v2_m64` | FP16 WMMA | 4.3329 | 4.3212 | 2.09× | `3.506e-04` | `4.330e-05` | 70 | 75,776 | 0 | 3 |
| `ed3dgs_fused_v8_split_m32_fp16_d4` | FP16 WMMA | 5.8704 | 5.8315 | 1.55× | `1.889e-04` | `2.488e-05` | 40 | 17,408 | 112 | 8 |
| **`ed3dgs_fused_v8_split_m64_fp16_d4`** | FP16 WMMA | 4.0353 | **3.9359** | **2.29×** | `1.889e-04` | `2.488e-05` | 80 | 34,816 | 112 | 6 |
| `ed3dgs_fused_v8_split_m64_fp16_d8c` | FP16 WMMA | 4.3945 | 4.2941 | 2.10× | `1.889e-04` | `2.488e-05` | 64 | 34,816 | 112 | 4 |
| `ed3dgs_fused_v8_split_m64_fp32_d8c` | FP32 BB + FP16 H | 5.2424 | 5.1608 | 1.75× | `1.711e-04` | `2.042e-05` | 64 | 34,816 | 112 | 4 |
| **`d3dgs_prefix_solo`** | FP32→FP16 | 0.1642 | **0.1545** | **29.6×** (vs PyTorch) | `9.668e-04` | `1.055e-04` | 28 | 6,592 | 0 | 6 |
| `d3dgs_fused_upstream_m16_d4` | FP16 (FP32 acc) | 17.3848 | 17.3747 | 0.58× | `8.401e-04` | `1.462e-04` | 48 | 29,056 | 0 | 7 |
| **`d3dgs_fused_upstream_m16_d8`** | FP16 (FP32 acc) | 17.3741 | **17.3617** | **0.58×** | `8.401e-04` | `1.462e-04` | 40 | 29,056 | 0 | 6 |
| `d3dgs_fused_upstream_m32_d4` | FP16 (FP32 acc) | 18.2764 | 18.2662 | 0.55× | `8.401e-04` | `1.462e-04` | 56 | 58,112 | 0 | 3 |
| `d3dgs_fused_upstream_m32_d8` | FP16 (FP32 acc) | 18.1784 | 18.1654 | 0.55× | `8.401e-04` | `1.462e-04` | 48 | 58,112 | 0 | 3 |
| `d3dgs_fused_upstream_m64_d4` | FP16 (FP32 acc) | 25.2008 | 25.1864 | 0.40× | `8.401e-04` | `1.462e-04` | 56 | 116,224 | 0 | 1 |
| `d3dgs_fused_upstream_m64_d8` | FP16 (FP32 acc) | 22.4577 | 22.4462 | 0.45× | `8.401e-04` | `1.462e-04` | 48 | 116,224 | 0 | 1 |

### 4.3 Step 2 & Step 3 Part 1：`ncu` 硬件瓶颈画像（产物：`ncu_step2_3/ncu_step2_3_summary.json`）

| Variant | K | ncu Dur (ms) | SM% | Ten% | L1% (eq ms) | L1Hit% | L2% | L2Hit% | L2 Total (MB) | Off-L2 Miss (MB) | GLd (M sec) | SMEM BankConf | Occ% | Loc (K sec) |
| --- | -: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ed3dgs_fused_v2_m16` | 1 | 6.0024 | 31.75 | 13.14 | 72.31 (`4.340`) | 25.98 | 51.45 | 97.05 | 2473.2 | **64.0** | 108.02 | 30.34M | 66.20 | 1228.5K |
| **`ed3dgs_fused_v2_m32`** | 1 | **3.9559** | 34.71 | 19.94 | 69.08 (`2.733`) | 20.49 | 41.78 | 95.63 | 1359.0 | **64.4** | 55.58 | 16.93M | 49.47 | 0.0K |
| `ed3dgs_fused_v2_m64` | 1 | 4.3861 | 24.33 | 17.98 | 44.20 (`1.939`) | 28.07 | 18.18 | 90.12 | 657.6 | 64.8 | 29.37 | 9.81M | 24.98 | 0.0K |
| **`ed3dgs_fused_v8_split_m64_fp16_d4`** | 3 | **4.0121** | 20.19 | 18.86 | 81.13 (`3.255`) | 61.03 | 16.67 | 81.14 | 570.6 | 148.9 | 46.59 | **0.54M** | 54.45 | 864.5K |
| `ed3dgs_fused_v8_split_m64_fp16_d8c` | 3 | 4.3299 | 18.68 | 17.47 | 74.87 (`3.242`) | 74.59 | 10.61 | 74.92 | 406.7 | 149.6 | 46.59 | **0.18M** | 69.37 | 1614.9K |
| `ed3dgs_fused_v8_split_m64_fp32_d8c` | 3 | 5.2247 | 36.72 | 13.87 | 83.49 (`4.362`) | 55.37 | 19.22 | 85.23 | 883.0 | 150.8 | 59.08 | 0.25M | 68.33 | 1615.9K |
| **`d3dgs_prefix_solo`** | 2 | **0.1935** | 55.77 | 0.00 | 26.17 (`0.051`) | 21.61 | 14.35 | 8.39 | 22.0 | 21.9 | 0.07 | 0.41M | 77.59 | 0.0K |
| **`d3dgs_fused_upstream_m16_d8`** | 1 | **17.3773** | 18.35 | 11.58 | **99.64** (`17.315`) | 50.16 | 51.33 | 99.58 | 6837.7 | **24.9** | **448.67** | 2.69M | 99.67 | 0.0K |
| `d3dgs_fused_upstream_m32_d8` | 1 | 18.4671 | 16.57 | 10.90 | 91.29 (`16.859`) | 82.93 | 16.66 | 95.93 | 2361.2 | 25.2 | **447.84** | 0.74M | 49.98 | 0.0K |
| `d3dgs_fused_upstream_m64_d8` | 1 | 22.7667 | 13.24 | 8.84 | 74.37 (`16.932`) | 73.04 | 21.09 | 99.34 | 3678.5 | 26.2 | **447.39** | 0.05M | 16.67 | 0.0K |

- **关键归因结论**：
  1. **E-D3DGS**：`v2` 扫描出 `M=32` 为最优（`3.91 ms`, `-34.1%` vs 上游 `M=16`, `2.31×` vs Serial `9.02 ms`），片外 Miss 流量从 `1,790 MB` 骤降至 `64.4 MB`（`-96.4%`）；`M=64` 因 `75.8 KB` SMEM 把 Occupancy 砍半至 `25.0%`（3 CTA/SM）而回退至 `4.32 ms`。`v8_split_m64_fp16_d4` 达 `3.94 ms`（两趟单分支各 `1.77 ms` + `residual_activate` `0.465 ms`），虽比 `v2_m32` 多 `84.5 MB` 中间残差片外流量，但凭借 `31×` 更低 SMEM Bank 冲突、`2.4×` 更低 L2 流量与更高 L1 命中率（`61.0%` vs `20.5%`）基本追平总耗时，且数值精度提升约 `2×`（FP32 WMMA 累加）。
  2. **Deformable-3D-Gaussians**：
     - `d3dgs_prefix_solo` 仅 `0.1545 ms`（`29.6×` 加速 vs PyTorch `4.57 ms`），`pe_pack` 仅 `0.1488 ms`、`SM 72.5%`、`Occ 95.9%`、`Miss 21.8 MB` 逼近理论带宽下限。
     - `d3dgs_fused_upstream` 虽然将片外 Miss 流量从 Serial 的 `1,847.6 MB` 压低 **`74×`** 至 `24.9 MB`，却全线慢于 Serial（最优 `M=16, d8` 为 `17.36 ms` vs Serial `10.02 ms`），且增大 `M`（`16 → 32 → 64`）单调变慢（`17.38 → 18.47 → 22.77 ms`）。`ncu` 钉死根因：上游循环把 `row` 放在 `k` 外侧，无跨行寄存器级权重复用，导致三种 `M` 均发射完全相同的 **`448M` Global Load Sectors（`14.3 GB` L1 权重流量）**，把 L1/TEX 钉死在 `99.64%`（`L1eq = 17.3 ms`）；同时大 `MlpScratch`（`29 → 58 → 116 KB`）随 `M` 增大将 Occupancy 压垮至 `16.7%`。

### 4.4 Step 3 Part 2：`d3dgs_fused_v8` 全 8 层与分段切层实测及 `ncu`（产物：`step3_v8_all.json`、`ncu_step3_v8/ncu_step3_v8_summary.json`）

全部 6 组变体均通过 `ptxas -v` 核验（`0 B` stack / `0` spill、`barriers == 3`）及 FP32 数值校验（`MaxAbs = 8.401e-04`、`RMSE = 1.462e-04`，与上游 WMMA 数值一致）：

| Variant | K | Eager (ms) | Graph (ms) | vs Upstream (`17.36`) | vs Serial `nocat` (`10.02`) | Regs | SMEM (B) | CTA/SM | ncu Dur (ms) | Ten% | L1% (eq ms) | GLd (M) | SWf (M) | Off-L2 Miss (MB) | Occ% |
| --- | -: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d3dgs_fused_v8_m32_d4` | 1 | 9.8752 | 9.8681 | 1.76× | 1.02× | 48 | 33,792 | 6 | 10.0546 | 20.01 | 85.65 (`8.612`) | 127.44 | 53.58 | 25.4 | 49.56 |
| `d3dgs_fused_v8_m64_d4` | 1 | 8.5468 | 8.5374 | 2.03× | 1.17× | 64 | 67,584 | 3 | 8.7683 | 22.95 | 64.16 (`5.626`) | 71.22 | 53.55 | 25.0 | 25.00 |
| `d3dgs_fused_v8_m32_d8c` | 1 | 8.8803 | 8.8724 | 1.96× | 1.13× | 48 | 33,792 | 5 | 8.9268 | 22.54 | 96.23 (`8.590`) | 127.44 | 53.60 | 25.1 | 82.75 |
| **`d3dgs_fused_v8_m64_d8c`** | 1 | 6.1340 | **6.1280** | **2.83×** | **1.63×** | 64 | 67,584 | 3 | **6.2293** | **32.30** | 91.00 (`5.669`) | **71.22** | **53.60** | **25.1** | 49.61 |
| `d3dgs_fused_v8_split_4_4` (`<0,4>+<4,8>`) | 2 | 6.4827 | **6.4593** | 2.69× | 1.55× | 64 | 67,584 | 3 | 6.5346 (`2.552 + 3.983`) | 30.80 | 87.94 (`5.747`: `2.307 + 3.440`) | 73.01 | 54.22 | 154.4 (`75.7 + 78.7`) | 49.53 |
| `d3dgs_fused_v8_split_2_6` (`<0,2>+<2,8>`) | 2 | 6.4760 | **6.4552** | 2.69× | 1.55× | 64 | 67,584 | 3 | 6.5157 (`1.108 + 5.407`) | 30.88 | 88.20 (`5.747`: `0.970 + 4.777`) | 73.01 | 54.22 | 154.4 (`75.2 + 79.3`) | 49.53 |

- **Step 3 Part 2 演进与核心归因**：
  1. **三阶段压榨 L1/TEX 墙**：上游 `m16_d8`（`17.36 ms`, `GLd 448.7M`, `L1 99.6%`）→ 初版紧凑 v8 `m64_d8c`（`9.09 ms`, `GLd 158.7M`, `SWf 106.3M`, `L1 97.1%`）→ 升级 **64-bit `uint2` 合并加载 + 4-lane shuffle** 消除半扇区过取并引入 **`N=16` 双列寄存器分块** 减半 `ldmatrix` wavefront 后，最终 `d3dgs_fused_v8_m64_d8c` 压至 **`6.1280 ms`**（`GLd` 降 **`-84.1%`** 至 `71.22M`、`SWf` 降 **`-49.6%`** 至 `53.60M`、Tensor 利用率升至 `32.30%`，`0 B` spill，片外 Miss 维持 `25.1 MB` 即较 Serial `-98.6%`）。
  2. **`8D kColSplit` 必要性实证**：`m64_d4` 与 `m64_d8c` 的 `GLd`（`71.22M`）、`SWf`（`53.6M`）和 `L1eq`（`5.63 vs 5.67 ms`）几乎完全一致，但 `m64_d4` 在 `3 CTA/SM` 下仅 `12` warps/SM（`Occ 25.0%`）耗时 `8.54 ms`，而 `m64_d8c` 在零额外 SMEM 下翻倍至 `24` warps/SM（`Occ 49.6%`）将延迟再降 **`-28.2%`** 至 `6.13 ms`。
  3. **分段切层带宽税极低且为 Colocation 创造均衡窗口**：`split_4_4` 与 `split_2_6` 经全局/L2 传递 `[111525, 256]` FP16 中间激活仅多出 `+129.3 MB` 片外流量与 **`+0.33 ms`（`+5.3%`）** 总耗时代价；其中 `split_2_6` 的 Seg 1 仅 `1.108 ms`（`L1eq = 0.970 ms`），`split_4_4` 的 Seg 1 仅 `2.552 ms`（`L1eq = 2.307 ms`），为 Step 4 推演「浅段融合 + Raster Colocation」vs「全 8 层融合 + 横向切高斯」提供了精确硬件依据。

## 5. 阻塞条件与下一步

- **当前阻塞**：无。
- **下一项具体动作**：本评估任务已全部闭环完成；待用户决定是否统一提交工作区改动，并在下一阶段另立独立 Spec 落地胜出的多模型 Colocation 内核（E-D3DGS `v8_split`/融合尾写回 或 `v8_dual` + 横向切高斯；Deformable-3D-Gaussians `d3dgs_fused_v8_m64_d8c` + 横向切高斯 / Dynamic Warp Re-specialization）。
