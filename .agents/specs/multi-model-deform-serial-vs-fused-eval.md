# 多模型 Deform 计算流拓展与串行/融合瓶颈评估 Spec（E-D3DGS & Deformable-3D-Gaussians）

- **状态**：已完成（结果已按新文档结构沉淀至 [多模型 Deform 计算流程、基线结果、瓶颈分析与优化方案](../docs/deform-models-and-optimization.md) 与 [Deform + Raster Colocation 参数配置、硬件约束与优化准则](../docs/colocation-design-and-principles.md)）
- **适用仓库**：`gsplat-ca-bench`（目标设备 `thor`：`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于提交 `933f00a`）
- **关联文档**：
  - [项目概览、脚本实现与运行方式](../docs/repo-overview.md)
  - [Phase 1：Deform Solo（v8 方案 3 + 多精度）实验结果与 NCU 剖析报告](../docs/deform-models-and-optimization.md)
  - [Phase 2：Raster Solo（v8 小 Batch + 保守椭圆裁剪）实验结果与 NCU 剖析报告](../docs/raster-analysis-and-optimization.md)
  - [Phase 3 & 4：v8 重新 Fuse、联合资源调优、协同 `8D` 与 NCU 剖析综合报告](../docs/colocation-design-and-principles.md)
  - [v8 融合 Kernel 设计准则、硬件资源权衡与跨负载/跨架构演进分析](../docs/colocation-design-and-principles.md)

---

## 1. 背景与动机

`gsplat-ca-bench` 目前仅覆盖 `4DGaussians`（DyNeRF 配置：`Linear(32→128)` + 5 个 2 层头，单高斯约 `93.6k` MACs）的 Deform MLP 与 Rasterization 融合评估。为了验证既有融合方法论在更广泛 Dynamic 3DGS 架构上的泛化边界，需将评测范围拓展至另外两类代表性动态 3DGS 模型：

1. **E-D3DGS**（ECCV 2024，上游 `JeongminB/E-D3DGS` 及推理融合变体 `fengqiyu0317/E-D3DGS`）：
   - 采用 32 维 Per-Gaussian Embedding + 256 维可学习时间表，以及 **Coarse + Fine 双分支**（每支结构为 `Linear(288→128)` + 5 个 `128→128→{3,3,4,1,48}` 头，最后双分支残差相加并做参数激活）。
   - 拆出每帧仅算一次的 `time_prefix` 后，单分支结构与 4DGS DyNeRF 同构，但双分支使单高斯 MLP 计算量与权重体积均翻倍（约 `187.1k` MACs / 高斯，FP16 权重约 `374 KB`）。
2. **Deformable-3D-Gaussians**（CVPR 2024，上游 `ingra14m/Deformable-3D-Gaussians` 及推理融合变体 `fengqiyu0317/Deformable-3D-Gaussians`）：
   - 采用坐标/时间 Sin/Cos Positional Encoding（Blender 场景附带 2 层 `timenet`）作为前缀，主干为 **8 层宽 256 的深层 MLP（`D=8, W=256`，第 4 层后 `skip@4` 拼接输入特征）** + 线性输出头（10 维）。
   - 无时空网格查表，单高斯 MLP 计算量约 `508.9k` MACs（约 4DGS DyNeRF 的 `5.4×`），FP16 权重约 `1.02 MB`。

在设计跨算子 Colocation（Deform 与 Raster 同 CTA/同 SM 并发）之前，需先通过硬件实测回答两个前置问题：
- 对这两类 Deform 计算量显著更重、权重体积更大的模型，**逐层串行执行 GEMM（Serial / Unfused）** 与 **多层纵向融合执行（Fused MLP）** 各自的真实耗时、显存/L2 激活流量与硬件瓶颈是什么？
- 在两种 Deform 执行模式下，各自为同 SM Raster 留出的 `L1/TEX`、`DRAM`、`SMEM/Reg` 余量分别是多少？Raster 应该与「多层融合 Deform」做 Colocation，还是与「单层/分段 GEMM」做 Colocation？

本 Spec 规范**先接入两模型 Deform 计算流、完成串行 vs 融合定量评测与硬件归因，再基于同 \(N\) 真实 Raster 基线推演 Colocation 方案**的第一阶段工作。

---

## 2. 目标、非目标与已确认边界

### 2.1 已确认需求（Confirmed）
- **支持两类新模型的 Deform 计算流**：在 `gsplat-ca-bench` 中完整实现 `E-D3DGS` 与 `Deformable-3D-Gaussians` 的 Deform 前向推理评测能力（覆盖「串行逐层执行」与「融合执行」两条路径）。
- **输入数据与 \(N\) 对齐约定**：
  - **Deform 侧**：使用确定性生成的**合成权重与输入特征**（遵循对应模型官方网络维度与初始化分布，确保无 NaN/Inf 且 ReLU 激活分布正常）；
  - **Raster 侧**：沿用现有**真实 `.pt` 快照**（`inputs/flame_steak_cam00_5f.pt`）及其已验证的 `v8` Raster 性能与 `ncu` 画像；
  - **高斯规模对齐**：Deform 与 Raster 默认严格使用**相同的 \(N\)，即真实 `.pt` 快照中的 \(N\)**（`flame_steak_cam00_5f.pt` 中 \(N = 111{,}525\)）；评测脚本保留可选 `--num-gaussians` 覆写开关，但**默认关闭（`None`）**，仅在显式传参时生效。
- **两模型具体覆盖范围（已确认）**：
  - **`E-D3DGS` 融合组**：本轮先实现 **`ed3dgs_fused_v2`**（上游 `M=16` 异步双缓冲双分支同核）与 **`ed3dgs_fused_v8_split`**（复用既有 `deform_mlp_v8_device.cuh` 跑两趟单分支 + 残差激活），暂不实现 `ed3dgs_fused_v8_dual`。
  - **`Deformable-3D-Gaussians` 网络配置**：本轮聚焦 **Blender `D8/W256` 配置（`is_blender=True, Input=93, Heads=10`）**，覆盖独立 `prefix`、Serial GEMM、`d3dgs_fused_upstream` 与紧凑/可切段 `d3dgs_fused_v8`。
- **阶段边界（先 Deform 评测，暂不做 Raster Colocation）**：
  - 本阶段聚焦分析两个模型 Deform 自身在 **串行执行 kernel vs 融合 kernel** 下的延迟、数值一致性、资源包络与 `ncu` 硬件瓶颈；
  - 本阶段**不实现**新模型的 `Deform + Raster` Colocation kernel，而是在获得实测 Deform `ncu` 指标后，与同 \(N\) 的既有 `Raster v8` 数据结合，定量评估 Raster 在串行/融合两种模式下的 Colocation 理论收益，作为下一阶段 Colocation 设计的直接输入。

### 2.2 非目标（本阶段不做）
- **不修改**现有 `4DGaussians` 基线与 `v8` 算子核心文件：`csrc/mixed_tensor_v7_ca.cu`、`csrc/bindings_tensor_v7_ca.cpp`、`csrc/include/deform_mlp_device.cuh`、`csrc/include/deform_mlp_v8_device.cuh`、`csrc/include/raster_b32_device.cuh`、`csrc/fused_v8_kernels.cu`、`csrc/bindings_v8.cpp`。
- **不实现** `E-D3DGS` 或 `Deformable-3D-Gaussians` 的 `Deform + Raster` 混合融合核（`Colocation` 留待本阶段瓶颈结论落地后另立 Spec）。
- **不实现** `ed3dgs_fused_v8_dual`（待对比 `ed3dgs_fused_v2` 与 `ed3dgs_fused_v8_split` 实测数据后再决定是否补充）。
- **不覆盖** `Deformable-3D-Gaussians` 的非 Blender（`Input=84`）与 6-DoF SE(3)（`Heads=13`）变体。
- **不修改**现有 `inputs/flame_steak_cam00_5f.pt` 文件格式，也不要求在本阶段向 Thor 传输两模型的真实训练 checkpoint。

---

## 3. 执行环境、资源依赖与约束

- **目标设备**：`thor`（NVIDIA Thor，`aarch64`，`sm_110`，20 SMs，CUDA `13.0`，Driver `580.00`，未锁频）。
- **项目根路径**：`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`。
- **运行环境**：`source env.sh`（复用 `../4DGaussians/.venv`，Python `3.10.22`，PyTorch `2.12.0+cu130`）。
- **基准 Raster 快照**：`inputs/flame_steak_cam00_5f.pt`（`cam00` 5 帧，\(N = 111{,}525\)，`1352×1014`，`5,440` 个 16×16 tiles）。
- **外部头文件依赖检查**：Thor 当前环境下未安装独立 CUTLASS 头文件（已检查无 `cutlass/arch/memory_sm80.h`）。因此在 `ed3dgs_fused_v2` 中复现 SM80+ 异步拷贝双缓冲时，采用标准 PTX 内联 `cp.async.cg.shared.global` / `cp.async.commit_group` / `cp.async.wait_group`，零外部依赖。
- **测量纪律**：所有 GPU 计时与 `ncu` 采集前需通过 `nvidia-smi` 确认设备空闲；CUDA Event 计时统一采用 `warmup=10, iters=50` 取中位数；`ncu` 采集统一记录 `--clock-control none` 下的核心硬件计数器，所有量化结论附带设备、\(N\)、精度、变体名及未锁频条件。

---

## 4. 两模型 Deform 计算流与对比路径设计

每个模型均实现**统一 FP32 参考基线**（用于数值误差核对），并横向对比 **Serial（串行逐算子）** 与 **Fused（融合 CUDA Kernel）** 两类路径。

### 4.1 Model 1：`E-D3DGS`

**固定网络规格（对应 DyNeRF `flame_steak` 结构）**：
- `N`：默认读取自 `--raster-pt`（`111,525`）；仅显式传入 `--num-gaussians` 时覆写；
- `gaussian_embedding_dim = 32`，`temporal_embedding_dim = 256`，`W = 128`，`D = 1`；
- Coarse + Fine 双分支，每支 5 个 2 层头：`ReLU → Linear(128,128) → ReLU → Linear(128, out)`，`out ∈ {3, 3, 4, 1, 48}`（总计 59 维）；
- 最终输出：`pts = base_pts + dx_c + dx_f`、`scales = exp(base_s + ds_c + ds_f)`、`rotations = normalize(base_r + dr_c + dr_f)`、`opacity = sigmoid(base_o + do_c + do_f)`、`sh = base_sh + dsh_c + dsh_f`。

**对比路径矩阵**：

| 路径 ID | 类别 | 计算流说明 | 精度 | 评测目的 |
| --- | --- | --- | --- | --- |
| `ed3dgs_serial_raw` | Serial | 逐层 PyTorch/cuBLAS：`cat([t_emb, g_emb])` (`288→128`) + 5 头独立 `Linear+ReLU` × 2 分支 + 残差激活（测 Eager 与 CUDA Graph） | FP32 / FP16 | 复现上游未拆时间前缀的朴素串行开销 |
| `ed3dgs_serial_prefix` | Serial | 拆出每帧 1 次 `time_prefix`（`frame_bias [2,128]`），核心每高斯 `32→128 + frame_bias` + 5 头独立 GEMM × 2 分支 + 残差激活（Eager + CUDA Graph） | FP32 / FP16 | 剥离冗余时间维度计算后的串行基线 |
| `ed3dgs_serial_merged_h1` | Serial | 同 `serial_prefix`，但将每支 5 个头第一层合并为单个 `Linear(128, 640)` GEMM（Eager + CUDA Graph） | FP16 (FP32 acc) | 测算串行大 GEMM 的 Tensor 利用率上限与 `[N, 640]` 层间激活流量税 |
| `ed3dgs_fused_v2` | Fused | 复现 `fengqiyu0317/E-D3DGS` 架构：`M=16`, `128 threads`, FP16 WMMA + SM80+ PTX `cp.async` 双缓冲第一层头权重，单核跑完双分支 + 残差激活 | FP16 WMMA (FP32 res/act) | 对照上游已有融合基线 |
| `ed3dgs_fused_v8_split` | Fused | 复用既有 `deform_mlp_v8_device.cuh`（`M=32/64`, 4× 寄存器权重复用, `4D`/`8D kColSplit`）：连续执行 Coarse、Fine 两趟单分支 kernel + 轻量残差激活融合 kernel | FP16 / FP32 | 验证“单分支权重 `187 KB` 保 L1 驻留 + 无 SMEM `residual`” vs “59 维中间残差写回税” |

### 4.2 Model 2：`Deformable-3D-Gaussians`（Blender `D8/W256`）

**固定网络规格（对应 D-NeRF Blender `D8/W256` 标准配置）**：
- `N`：默认读取自 `--raster-pt`（`111,525`）；仅显式传入 `--num-gaussians` 时覆写；
- `is_blender = True`：`Input = 93`（`63` 维 xyz PE + `30` 维 `timenet` 输出，对齐缓冲 `kFeatureWidth = 96`）；
- `D = 8, W = 256, skips = [4]`：`L0(93→256)` → `L1..L4(256→256)` → `cat([features(93), h4(256)])` → `L5(349→256)` → `L6..L7(256→256)` → 输出头 `10` 维（`dx:3, dr:4, ds:3`）；
- 独立 `prefix`：`xyz` 10 频 Sin/Cos PE + 全局 1 次 `timenet(13→256→30)` → `[N, 96]` FP16 特征。

**对比路径矩阵**：

| 路径 ID | 类别 | 计算流说明 | 精度 | 评测目的 |
| --- | --- | --- | --- | --- |
| `d3dgs_prefix_solo` | Prefix | 单独测逐高斯 Sin/Cos PE + `timenet` 写出 `[N, 96]` FP16 特征的延迟与 `ncu` | FP32 → FP16 | 量化 Prefix 独立开销，与核心 MLP 解耦 |
| `d3dgs_serial_mlp` | Serial | 消费 `[N, 96]` 特征，逐层跑 8 层 `Linear+ReLU`（含 L4 后 `torch.cat`）+ 合并头 `Linear(256, 10)`（测 Eager 与 CUDA Graph） | FP32 / FP16 (FP32 acc) | 标准 cuBLAS 逐层串行基线 |
| `d3dgs_serial_mlp_nocat` | Serial | 同 `serial_mlp`，但 L5 拆为 `h4·W5_h + features·W5_x`（或预分配拼槽）消除 `torch.cat` 拷贝（CUDA Graph） | FP16 (FP32 acc) | 测算无框架拷贝干扰的纯净逐层 GEMM 下界与 7 层 `[N, 256]` 激活带宽税 |
| `d3dgs_fused_upstream` | Fused | 复现 `fengqiyu0317/Deformable-3D-Gaussians` 架构：`M=32`, `128/256 threads`, FP16 WMMA + FP32 累加（含原版 `MlpScratch` 布局） | FP16 WMMA (FP32 acc) | 对照上游已有融合基线，实测其大 SMEM（~58.5 KB）的占用率瓶颈 |
| `d3dgs_fused_v8` | Fused | 紧凑重构版：消除 FP32 `hidden` SMEM（寄存器内 ReLU+转 `half` 写回紧凑 ping-pong 缓冲）、释放前 4 层 `skip@4` SMEM 占位；支持 `M ∈ {32, 64}`、`4D / 8D(kColSplit)` 及编译期 `<StartLayer, EndLayer>` 分段（评测全 8 层 vs `4+4` / `2+6` 分段） | FP16 WMMA (FP32 acc) | 定位融合核的真实性能上限，以及切段融合（\(k \in \{2, 4, 8\}\)）在 \(N=111\text{k}\) 下的带宽/缓存拐点 |

---

## 5. 模块化代码布局与接口约束

为确保代码清晰、可维护且与既有 4DGS 评测完全解耦，所有新增内容按独立模块放置：

| 文件路径（相对 `gsplat-ca-bench/`） | 职责与接口约定 |
| --- | --- |
| `synthetic_deform_inputs.py` | 默认读取 `--raster-pt`（`inputs/flame_steak_cam00_5f.pt`）获取真实 `N`（不修改原 `.pt`），仅在显式提供 `--num-gaussians` 时覆写 `N`；按固定随机种子生成 `E-D3DGS` 与 `Deformable-3D-Gaussians` 的合成输入特征、FP32 权重及各融合核所需的打包 FP16 权重，并提供纯 PyTorch FP32 参考输出函数用于精度核对。 |
| `csrc/include/deform_ed3dgs_device.cuh` | `E-D3DGS` 设备侧融合实现（遵守 `fusion_contract.cuh` 命名 barrier 契约，不调用 `__syncthreads()`）：包含 `ed3dgs_fused_v2`（SM80+ PTX `cp.async` 双缓冲）及 `ed3dgs_fused_v8_split` 所需的轻量残差激活合并核。 |
| `csrc/include/deform_d3dgs_device.cuh` | `Deformable-3D-Gaussians` 设备侧实现（遵守 `fusion_contract.cuh` 契约）：包含 `d3dgs_prefix_device`、`d3dgs_fused_upstream_device` 及紧凑重构版 `d3dgs_fused_v8_device<TileRows, DeformWarps, CoopMode, StartLayer, EndLayer>`。 |
| `csrc/deform_models_kernels.cu` | 薄 `__global__` 入口与 host launcher，按编译期宏实例化对应变体，暴露 `resources()` 返回 `{numRegs, sharedSizeBytes, localSizeBytes, maxThreadsPerBlock, maxActiveBlocksPerSM}`。 |
| `csrc/bindings_deform_models.cpp` | PyBind11 绑定：统一暴露 `forward(...)` 与 `resources()`。 |
| `loader.py` | 增量新增 `ED3DGS_VARIANTS` 与 `D3DGS_VARIANTS` 注册表（不动原有 `VARIANTS` / `DEFORM_V8_VARIANTS` / `RASTER_V8_VARIANTS` / `FUSED_V8_VARIANTS`）。 |
| `bench_deform_models.py` | 统一命令行评测脚本：支持 `--model {ed3dgs, d3dgs}`、`--raster-pt inputs/flame_steak_cam00_5f.pt`、可选 `--num-gaussians`（默认 `None`，关闭覆写）、`--mode {serial, fused, all}`、`--graph`、`--warmup`、`--iters`、`--json-out`；输出延迟统计、相对 FP32 参考的分头 `max_abs_diff` / `rmse`、静态资源包络，并支持 `--ncu-single-launch` 供 `ncu` 精准采集。 |

**接口前向兼容约束（为下一阶段 Colocation 铺路）**：
- `deform_ed3dgs_device.cuh` 与 `deform_d3dgs_device.cuh` 的所有融合设备函数，从第一天起即遵循 [fusion_contract.cuh](../../csrc/include/fusion_contract.cuh) 契约（独立 `Scratch`、显式模板 `SyncPolicy`、禁用 `__syncthreads()`、单 tile 入口函数），后续若决定接入 Raster Colocation，可直接挂入 `fused_v8_kernels.cu` 同款 Persistent 外壳而无需重写核心算子。

---

## 6. 评测方案与 Colocation 收益预判框架

### 6.1 采集指标（逐变体统一）
1. **端到端算子延迟**：CUDA Event 中位数（`warmup=10, iters=50`），Serial 路径同时记录 Eager 与 CUDA Graph 耗时，拆出 launch 开销；
2. **数值精度**：全部变体与同输入下的 FP32 PyTorch 参考输出比对，报告整体及各输出头的 `max_abs_diff` 与 `RMSE`；
3. **静态资源包络**：`numRegs`、`sharedSizeBytes`、`localSizeBytes`、`barriers`、`maxActiveBlocksPerSM`；
4. **`ncu` 硬件瓶颈画像**（挑代表性 Serial 关键层与 Fused 变体采集）：
   - `Duration`
   - `sm__throughput.avg.pct_of_peak_sustained_elapsed`（Compute SM）
   - `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`（Tensor Pipe）
   - `l1tex__throughput.avg.pct_of_peak_sustained_elapsed`（L1/TEX）
   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` & `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum`
   - `lts__t_bytes.sum` & `lts__t_sector_hit_rate.pct`（L2 流量与命中率）
   - `dram__bytes.sum` & `dram__throughput.avg.pct_of_peak_sustained_elapsed`
   - `sm__warps_active.avg.pct_of_peak_sustained_active` & `l1tex__t_sectors_pipe_lsu_mem_local_op_{ld,st}.sum`（Occupancy & Spill）

### 6.2 串行 vs 融合模式下的 Raster Colocation 理论评估方法
在**不写新 Colocation kernel** 的前提下，将本阶段实测的 Deform 指标与同 `.pt`（\(N = 111{,}525\)）下既有 `Raster v8`（`r8_b64`: `2.226 ms`, `L1/TEX ≈ 0.94 ms-eq`；`r4_b32`: `2.570 ms`, `L1/TEX ≈ 0.61 ms-eq`）并排分析：
1. 计算两个模型在 Serial 与 Fused 模式下的 **负载比 \(T_D / T_R\)** 与 **零争用理论融合上限** \(\frac{T_D + T_R}{\max(T_D, T_R)}\)；
2. 按资源守恒律分别估算两种模式与 Raster 同 SM 并发的 **共享资源下界**：
   $$T_{\text{bound}} = \max\!\Big(T_R,\; T_D,\; \text{L1\_eq}(R) + \text{L1\_eq}(D),\; \text{DRAM\_eq}(R) + \text{DRAM\_eq}(D)\Big)$$
3. 结合静态 `SMEM + Regs` 预算与 `L2` 激活驻留分析，在最终评估报告中给出明确决策建议：
   - 对 `E-D3DGS`：应采用「单分支拆分后与 Raster 融合」、「双分支同核融合」还是「串行 GEMM 插入 Raster」；
   - 对 `Deformable-3D-Gaussians`：应采用「单层 GEMM 插入 Raster」、「分段（如前 \(k\) 层）融合 + Raster」还是「全 8 层紧凑融合 + 横向切高斯 / Persistent 动态借调」。

---

## 7. 任务步骤

1. **构建统一输入与 Serial 基线评测框架**：实现 `synthetic_deform_inputs.py`（默认读取 `.pt` 中 \(N = 111{,}525\)，保留默认关闭的 `--num-gaussians` 覆写开关）与 `bench_deform_models.py` 的 Serial 路径（Eager + CUDA Graph + FP32 参考校验），并在 Thor 上对 `E-D3DGS` 和 `Deformable-3D-Gaussians`（Blender）完成 Serial 耗时与关键层 `ncu` 基线采集。
2. **接入 `E-D3DGS` 融合路径与对比归因**：实现 `deform_ed3dgs_device.cuh`（`ed3dgs_fused_v2` + `ed3dgs_fused_v8_split` 合并激活）并接入 `loader.py` / `bench_deform_models.py`，完成精度验证、延迟对比与 `ncu` 瓶颈剖析。
3. **接入 `Deformable-3D-Gaussians` 融合路径与对比归因**：实现 `deform_d3dgs_device.cuh`（`d3dgs_prefix_solo` + `d3dgs_fused_upstream` + `d3dgs_fused_v8` 含 `<StartLayer, EndLayer>` 切段），完成精度验证、延迟对比与 `ncu` 瓶颈剖析。
4. **综合对比报告与 Colocation 路线推演**：沉淀正式文档至 `.agents/docs/multi-model-deform-serial-vs-fused-results.md`（更新 `.agents/index.md`），输出三模型（4DGS / E-D3DGS / Deformable-3DGS）串行 vs 融合的定量对比表、硬件瓶颈归因，以及下一阶段 Colocation 的具体方案建议。

---

## 8. 验收标准（可观察结果）

- **架构无侵入**：既有 `4DGaussians` v7/v8 代码与测试入口行为完全不变，现有 `bench.py --variant fused_v8_pers_r8_b64_m64_fp16_c4` 仍可独立运行通过。
- **输入 \(N\) 严格对齐**：`bench_deform_models.py` 默认从 `inputs/flame_steak_cam00_5f.pt` 读取真实 \(N = 111{,}525\) 并打印核验，`--num-gaussians` 默认关闭；支持固定随机种子复现。
- **数值正确性**：在 Thor 上，两模型所有 Serial 与 Fused 变体均通过相对 FP32 PyTorch 参考实现的数值校验（FP32 路径达标近零误差，FP16 WMMA 路径无 NaN/Inf 且分头 RMSE 处于合理 FP16 误差带内）。
- **可归因的数据闭环**：针对 `E-D3DGS`（`v2` + `v8_split`）与 `Deformable-3D-Gaussians`（Blender `D8/W256`），均具备完整的「Serial (Eager / CUDA Graph) vs Fused (Upstream / v8)」延迟、静态资源与 `ncu` 硬件计数器实测结果，并完成与同 \(N\) 既有 Raster v8 数据的 Colocation 收益推演文档。

---

## 9. 后续扩展钩子（不在本轮范围）

- 若 `ed3dgs_fused_v8_split` 实测显示 59 维中间残差写回税显著高于双分支 L1 冲刷代价，可按需补测 `ed3dgs_fused_v8_dual`；
- 若后续需要验证 `Deformable-3D-Gaussians` 在小 \(N\)（如 D-NeRF 常见的 \(N = 50{,}000\)）下的 L2 驻留拐点，可直接启用已预留的 `--num-gaussians` 开关补充扫描；
- 本阶段结论收敛后，另立独立 Spec 实现胜出路线的 `Deform + Raster` Colocation 内核并接入真实 `.pt` Raster 端到端实测。
