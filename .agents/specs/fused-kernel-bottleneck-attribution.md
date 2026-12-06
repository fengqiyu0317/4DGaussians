# 融合 Kernel 性能瓶颈归因实验 Spec

- **状态**：已确认（待新会话执行）
- **适用仓库**：`gsplat-ca-bench`（目标设备 `thor`：`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基线 commit `bc43e00`）
- **关联文档**：
  - [项目概览、脚本实现与运行方式](../docs/overview-and-usage.md)
  - [内核变体与超参说明](../docs/kernel-parameters.md)
  - [Thor 基线实验结果](../docs/thor-baseline-results.md)

---

## 1. 背景与动机

在 NVIDIA Thor（`sm_110`，CUDA `13.0`，Driver `580.00`，未锁频）的基线测试中（输入 `inputs/flame_steak_cam00_5f.pt`，`warmup=10, iters=50`，默认变体 `tensor_v7_ca`）：

- 独立算子中位数耗时：`solo_raster = 3.91 ms`，`solo_mlp = 4.90 ms`，串行之和 `8.81 ms`。
- 理想零争用融合下界为 \(\max(3.91, 4.90) = 4.90\text{ ms}\)（理论加速比上限约 \(1.80\times\)）。
- 实际融合耗时 `fused = 8.30 ms`，相对串行之和加速比仅 `1.061×`（仅隐藏 `0.51 ms`，有效重叠率约 13%），与理想下界存在 **`3.40 ms` 的性能缺口**。

虽然光栅化主要使用 CUDA Core / SFU、Deform MLP 使用 Tensor Core (WMMA)，但两者同 CTA 并发时，实际性能受三个正交维度制约：

1. **维度 A — 静态资源包络惩罚（寄存器 Spill / Occupancy 下降 / L1 被 SMEM 挤压）**：融合后 Deform 活跃 warp 从 32 降至 16 warps/SM、Raster 从 48 降至 32 warps/SM，静态 smem 增至 `22,124 B`（4 CTA/SM 占 ~88.5 KB），且 Deform 寄存器上限由 44 被压至 40 regs/thread。
2. **维度 B — 时间轴不对齐与木桶空等（Raster 长尾与静态 1:1 CTA 绑定）**：Deform 每 tile 计算量近似均匀，而 3DGS Raster 负载极度偏态；CTA 资源需等内部全部 warp 完工后才释放，造成轻 tile 空等 Deform、重 tile 空等 Raster，以及 `candidate_aware` 预测偏差。
3. **维度 C — 同 SM 微架构动态争用（内存带宽 / Cache / LSU / 指令发射 Bound）**：双方可能共同争用 L1/L2/DRAM 带宽（Thor 为 SoC 统一内存体系）、LSU/SMEM 队列或 Warp Scheduler Issue Slot，或 Deform MLP 本身在小批量 \(M=16\) 下并非纯 Tensor Core bound。

本 Spec 定义一套**无侵入、可复现的四阶段归因实验**，定量评估上述三个维度各自对 `3.40 ms` 缺口的贡献，为后续 kernel 重构确定最高优先级优化方向。

---

## 2. 目标与非目标

### 2.1 目标（已确认）
- 定量拆解三个维度对 `tensor_v7_ca` 融合收益受限的各自贡献（静态包络惩罚 vs CTA 内时间不对齐 vs 微架构动态争用）。
- 在不修改现有 CUDA kernel 算术逻辑的前提下，完成 `ptxas` 编译资源核查、`mode=0/1/2` 消融、`profile=True` 片上时间戳剖析、`VARIANTS` 与 `blocks` 敏感度扫描，以及 `ncu` 硬件计数器对比。
- 产出结构化归因报告（沉淀至 `.agents/docs/` 并更新 `.agents/index.md`），附带明确测试条件、原始统计 JSON/CSV 及下一步优化优先级结论。

### 2.2 非目标
- 本任务**不修改** `csrc/mixed_tensor_v7_ca.cu`、`csrc/bindings_tensor_v7_ca.cpp`、`csrc/include/deform_mlp_device.cuh` 的算子实现与数值语义。
- 不修改同级 `../4DGaussians` 仓库及 `/data/gsplat-wide-thor-20261103/assets/` 只读资产。
- 不在本阶段直接实施优化改写（如重写持久化队列、改动权重布局或改写 WMMA 调度）；优化实现另立 Spec。
- 不执行未获授权的 GPU 锁频或系统级 `sudo` 权限修改（若 `ncu` 遇权限阻塞，见第 5 节阶段 4 阻塞判据）。

---

## 3. 执行环境、资源依赖与约束

### 3.1 设备与运行环境
- **目标设备**：SSH 别名 `thor`（Linux `aarch64`，NVIDIA Thor `sm_110`，CUDA `13.0`，Driver `580.00`）。
- **项目根目录**：`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`。
- **环境激活**：`source env.sh`（复用 `../4DGaussians/.venv` 的 Python `3.10.22` + PyTorch `2.12.0+cu130`，JIT 缓存位于 `.cache/torch_extensions/`）。
- **Profiling 工具**：`/usr/local/cuda/bin/ncu`（Nsight Compute）、`/usr/local/cuda/bin/nsys`（已确认存在；`source env.sh` 后 `/usr/local/cuda-13.0/bin` 在 `PATH` 中）。

### 3.2 输入资源
- 唯一必选快照：`inputs/flame_steak_cam00_5f.pt`（5 帧，覆盖 `cam00` 索引 `0, 12, 24, 36, 48`，\(N = 111{,}525\)，分辨率 `1352×1014`，`5,440` Raster tiles，`6,971` Deform tiles，`extra = 1,531`）。
- 若该文件缺失，标记阻塞，不得自行伪造合成数据替代。

### 3.3 涉及模块与稳定符号
- `loader.py`：`load_extension(variant, verbose=False)`、`VARIANTS`（9 个变体）。
- `bench.py`：标准耗时与数值一致性评测入口。
- `csrc/bindings_tensor_v7_ca.cpp` 导出接口：
  - `ext.forward(raster, mlp, width, height, blocks=0, mode=2, profile=False, candidate_aware=True)`
  - `ext.raster_forward(raster, width, height)`
  - `ext.mlp_forward(mlp, blocks=0)`
  - `ext.resources()`、`ext.standalone_resources()`
- `csrc/mixed_tensor_v7_ca.cu` 中用于 `ncu --kernel-name` 过滤的 `extern "C"` 稳定内核符号：
  - 独立光栅化：`gsplat_raster_standalone`（默认变体）、`gsplat_raster_standalone_wide`（`wide*` 变体）
  - 独立 MLP：`gsplat_deform_tensor_v7_standalone`
  - 融合内核：`gsplat_mix_render_deform_tensor_v7_ca`、`gsplat_mix_render_deform_tensor_v7_ca_wide*` 及 `gsplat_mix_render_deform_tensor_v7_ca_wide_r8_d8_lean`

### 3.4 硬性运行约束（已确认）
- **GPU 占用前置检查**：每次执行 GPU 命令前必须运行 `nvidia-smi`，确认 GPU 0 无其他计算进程（忽略桌面 Xorg/gnome 进程）；若有其他计算任务占用，暂停并报告阻塞。
- **频率与测试条件记录**：Thor 默认未锁频，所有量化结果必须记录采集日期、设备、未锁频状态、`warmup` / `iters`、具体帧索引与参数组合。
- **数值一致性校验**：所有完整融合配置（`mode=2`）均须核对 `rgb_max_abs_diff` 与 `mlp_max_abs_diff` 并与基线对照；在 `mode=0`（无 Deform）和 `mode=1`（无 Raster）下，未激活子组的输出差异不视为错误，仅核对激活侧输出。
- **临时分析脚本与原始产物路径**：若需编写诊断脚本做 `profile=True` 离线分析或批量矩阵汇总，统一放至 `.cache/attribution/`（或按需保存为独立工具脚本并说明用途）；所有原始 JSON/CSV/`ncu` 报告统一输出至 `.cache/attribution/`，避免污染仓库根目录。

---

## 4. 关键接口语义与实验陷阱（执行必读）

1. **`out[8]`（`timing`，`int64`，形状 `[physical, 4]`）的硬件语义**：
   - 列 `0, 1`：Raster 子组（`tid == 0`）记录的起止 `clock64()`；
   - 列 `2, 3`：Deform 子组（`tid == kMixedRasterThreads`）记录的起止 `clock64()`；
   - **重要限制**：`clock64()` 是**单 SM 局部时钟周期计数器**，不同 SM 间起点不同步。同一 CTA 内的差值（\(\Delta t_R = t_1 - t_0\)、\(\Delta t_D = t_3 - t_2\)、以及单 CTA 重叠周期 \(\text{overlap}_b\)）完全精确；**禁止**用跨 CTA 的 `min(start)` / `max(end)` 拼接全局跨 SM 时间线。若需观察全局波次尾效应，须改用 `nsys` 或按每 CTA 耗时分布（P90/P99/Max）间接评估。
2. **`out[9]`（`assignments`，`int32`，形状 `[physical, 4]`）的列定义**：
   - 列 `0`：该 CTA 分配到的 Deform tile 数量（`paired` 模式下为 `1` 或 `2`）；
   - 列 `1`：`shared_extra_rank`（`>= 0` 表示分配到额外 Deform tile，`-1` 表示无）；
   - 列 `2`：`paired` 生效标志（`1` 或 `0`）；
   - 列 `3`：`tile_candidates(raster, block)`（该像素 tile 的候选高斯数量）。
3. **`tensor_v7_ca_wide_r8_d8_lean` 的快速路径条件**：
   - 仅当 `mode == 2 && !profile && candidate_aware && physical == raster_tiles` 时才派发 `gsplat_mix_render_deform_tensor_v7_ca_wide_r8_d8_lean`；开启 `profile=True` 或 `mode != 2` 会回退到常规混合内核。分析 `lean` 变体时须区分这一行为。
4. **`bench.py` 对 `mode=0/1` 的限制**：
   - `bench.py` 无条件校验 `rgb_max_diff` 与 `mlp_max_diff`，运行 `mode=0` 或 `mode=1` 时关闭侧的 diff 会非零，属正常现象；归因脚本应按 `mode` 仅校验激活侧，或明确标注非激活侧 diff 忽略。

---

## 5. 四阶段归因实验设计（已确认方案）

### 阶段 1：维度 A — 静态资源包络与寄存器 Spill 评估

**目的**：在不引入双方动态争用的前提下，量化“仅装入融合 CTA 外壳”对 Raster 与 Deform 各自的净退化。

1. **编译期 `ptxas -v` 资源与 Spill 采集**：
   - 针对 `tensor_v7_ca`（以及阶段 3 中代表性变体 `wide_r4_d8`、`wide_r8_d8`、`wide_r8_d8_3cta`、`wide_r8_d8_reuse`、`wide_r8_d8_lean`），采集完整 `--ptxas-options=-v` 输出（若 `.cache/torch_extensions/` 已存在预编译产物，可指向 `.cache/attribution/ptxas_probe/` 独立目录编译或直接用 `nvcc --ptxas-options=-v -c` 采集，**不破坏已有缓存**）。
   - 记录每个内核符号的：`registers`、`smem`、`cmem`、`lmem (stack frame)`、`spill stores`、`spill loads`，并与 `ext.resources()` / `ext.standalone_resources()` 交叉核对。
2. **壳内孤立消融（`mode=0/1/2` vs `solo`）**：
   - 在默认 `tensor_v7_ca`、`blocks=0`、`candidate_aware=True`、`warmup=10, iters=50` 下，覆盖全部 5 帧测得：
     - \(T_{\text{solo,R}}\)（`raster_forward`）、\(T_{\text{solo,D}}\)（`mlp_forward`）
     - \(T_{\text{shell,R}}\)（`forward(..., mode=0)`）、\(T_{\text{shell,D}}\)（`forward(..., mode=1)`）
     - \(T_{\text{fused}}\)（`forward(..., mode=2)`）
   - 计算静态资源包络退化量：

$$\Delta_{\text{env,R}} = T_{\text{shell,R}} - T_{\text{solo,R}}, \qquad \Delta_{\text{env,D}} = T_{\text{shell,D}} - T_{\text{solo,D}}$$

$$\text{壳内理论下界 } T_{\text{shell,lb}} = \max(T_{\text{shell,R}}, T_{\text{shell,D}})$$

### 阶段 2：维度 B — CTA 内时间重叠、Raster 长尾与宏观争用系数评估

**目的**：量化单 CTA 内部“真正双跑”与“单边空等”的周期占比、Raster 负载长尾偏态、`candidate_aware` 预测准确度，以及微架构动态争用的宏观膨胀比。

1. **全 CTA 片上 `clock64()` 采样**：
   - 固定默认 `tensor_v7_ca`、`blocks=0`，对 frame `000`（并抽验 frame `024` 或全 5 帧以确认跨帧稳定性）分别执行：
     - `mode=0, profile=True, candidate_aware=True`
     - `mode=1, profile=True, candidate_aware=True`
     - `mode=2, profile=True, candidate_aware=True`
     - `mode=2, profile=True, candidate_aware=False`（`candidate_aware` 消融）
   - 另补一组 `profile=False` 下的 `--no-candidate-aware` 正式 CUDA Event 耗时对比（`warmup=10, iters=50`）。
2. **离线统计口径（伪代码定义）**：
   - 对每个 CTA \(b \in [0, 5440)\)，在 `mode=2` 下：
     ```text
     dt_R[b]      = t1[b] - t0[b]
     dt_D[b]      = t3[b] - t2[b]
     overlap[b]   = max(0, min(t1[b], t3[b]) - max(t0[b], t2[b]))
     cta_span[b]  = max(t1[b], t3[b]) - min(t0[b], t2[b])
     wait_R[b]    = max(0, dt_R[b] - overlap[b])   # Deform 已完，干等重 Raster
     wait_D[b]    = max(0, dt_D[b] - overlap[b])   # 轻 Raster 已完，干等 Deform
     ```
   - 必须输出以下统计量：
     - `dt_R`、`dt_D`、`cta_span` 的分位数：`min / P25 / P50 / P75 / P90 / P95 / P99 / max / mean`，并区分 `deform_tiles_assigned == 1` 与 `== 2` 两组子集。
     - 全图 CTA 周期聚合占比：\(\sum \text{overlap} / \sum \text{cta\_span}\)、\(\sum \text{wait\_R} / \sum \text{cta\_span}\)、\(\sum \text{wait\_D} / \sum \text{cta\_span}\)。
     - **`candidate_aware` 准确度**：计算 `out[9][:, 3]`（候选高斯数）与实测 `dt_R`（`mode=0` 及 `mode=2`）的 Spearman 秩相关系数与 Pearson 相关系数，并统计“高候选数（如 Top-20%）但实际耗时偏低（早退）”的错配比例。
     - **宏观争用膨胀比（维度 C 预判）**：按同一 `block` 索引计算：
       - \(S_R(b) = \text{dt\_R}^{\text{mode2}}[b] / \text{dt\_R}^{\text{mode0}}[b]\)（针对有实际重叠且 `dt_R_mode0 > 0` 的 CTA 子集，报告 P50/P90 及加权总周期比 \(\sum \text{dt\_R}^{\text{mode2}} / \sum \text{dt\_R}^{\text{mode0}}\)）；
       - \(S_D(b) = \text{dt\_D}^{\text{mode2}}[b] / \text{dt\_D}^{\text{mode1}}[b]\)（同理报告 P50/P90 及总周期比）。

### 阶段 3：跨变体资源配比、权重复用与网格规模敏感度扫描

**目的**：通过改变编译期与运行期旋钮，交叉验证维度 A（warp 配比、寄存器松绑）、维度 B（`blocks` 与 `candidate_aware`）、维度 C（`REUSE_WEIGHTS`）的真实性能弹性。

1. **`VARIANTS` 全量矩阵（全部 9 个变体）**：
   - `tensor_v7_ca`、`tensor_v7_ca_wide`、`wide_r6`、`wide_r4`、`wide_r4_d8`、`wide_r8_d8`、`wide_r8_d8_3cta`、`wide_r8_d8_reuse`、`wide_r8_d8_lean`。
   - 对每个变体，在 `blocks=0, candidate_aware=True, warmup=10, iters=50` 下测 `mode=2` 与 `solo_raster`/`solo_mlp`（至少覆盖 frame `000`，对 Top-3 变体及默认变体补齐全部 5 帧），并记录 `ext.resources()` 与 `rgb_diff`/`mlp_diff`。
   - 对关键对照变体（至少含 `wide_r4_d8`、`wide_r8_d8`、`wide_r8_d8_3cta`、`wide_r8_d8_reuse`）额外测 `mode=0` 与 `mode=1`，直接观察：
     - `r8_d8` vs `r8_d8_3cta`：放松 `MIN_BLOCKS`（4→3）对 \(T_{\text{shell,D}}\) 与 \(T_{\text{fused}}\) 的影响；
     - `r8_d8` vs `r8_d8_reuse`：权重复用对 \(T_{\text{shell,D}}\) 与 \(T_{\text{fused}}\) 的影响；
     - `d4` vs `d8`：Deform warp 翻倍对延迟隐藏与重叠率的影响。
2. **`blocks > 0` 网格规模小范围扫描（实现建议）**：
   - 先查询 Thor GPU 0 的 `multiProcessorCount`（记为 \(N_{\text{SM}}\)）。
   - 在默认 `tensor_v7_ca`（及阶段 3 最优变体）上测试 `blocks` 取 `0`、\(2 N_{\text{SM}}\)、\(4 N_{\text{SM}}\)、\(8 N_{\text{SM}}\)（注意：`blocks > 0` 时 `candidate_aware` 自动关闭，需同步核对数值一致性并记录）。

### 阶段 4：维度 C — `ncu` 底层微架构硬件计数器精准剖析

**目的**：对关键内核采集硬件性能计数器，钉死究竟是哪条算术管线、缓存层级或队列限制了吞吐。

1. **权限与冒烟检查**：
   - 运行一次最小 `ncu --metrics gpu__time_duration.sum` 探测是否具备无 `sudo` 采计数器权限。
   - **阻塞判据**：若提示 `ERR_NVGPUCTRPERM`（权限不足），**不得自行尝试提权或绕过**；记录精确报错并报告用户，阶段 1–3 结论依然独立成立并完成归档。
2. **采集对象（单帧 frame `000`，`--launch-skip` 跳过 warmup，单次采集）**：
   - 至少包含 4 个内核目标：
     1. `gsplat_raster_standalone`（来自 `solo_raster`）
     2. `gsplat_deform_tensor_v7_standalone`（来自 `solo_mlp`）
     3. `gsplat_mix_render_deform_tensor_v7_ca`（基线 `mode=2`，按需补采 `mode=0/1` 作同壳对照）
     4. 阶段 3 选出的**最快融合变体**（如 `r8_d8_lean` / `r8_d8_reuse` / `r4_d8` 中实际最优者）
3. **必采指标集合（`SpeedOfLight` / `ComputeWorkloadAnalysis` / `MemoryWorkloadAnalysis` / `SchedulerStats` / `WarpStateStats` / `Occupancy`）**：
   - **SOL 与管线利用率**：SM Throughput %、Memory Throughput %、Tensor/HMMA Pipe %、FMA/FP32 Pipe %、SFU/XU Pipe %、LSU Pipe %、L1/TEX %、L2 %、DRAM %。
   - **缓存与访存放大**：L1/TEX Hit Rate、L2 Hit Rate、Global Load/Store Sectors、L2 Read/Write Bytes、DRAM Read/Write Bytes、Local Memory Sectors（验证 spill 真实开销）、Shared Memory Bank Conflicts / Wavefronts。
   - **发射与停顿归因**：Achieved Occupancy、Active Warps / Scheduler、Eligible Warps / Scheduler、Issued IPC，以及 Top-5 Warp Stall Reasons（重点关注 `long_scoreboard`、`short_scoreboard`、`mio_throttle`、`math_pipe_throttle`、`not_selected`、`barrier`、`wait`）。

---

## 6. 归因综合判定矩阵（分析要求）

报告必须将四阶段观测映射到以下判定框架，明确给出三个维度的主次排序（主瓶颈 / 次瓶颈 / 非瓶颈），并量化解释基线 `3.40 ms` 缺口：

| 维度 | 核心观测证据 | 判定为主要瓶颈的信号 | 对应的下一阶段优化方向建议 |
| --- | --- | --- | --- |
| **A. 静态资源包络 / Spill** | `ptxas -v` spill 统计；\(\Delta_{\text{env,R}}\) 与 \(\Delta_{\text{env,D}}\)；`3cta` / `d8` 增益 | `spill > 0` 或 \(\Delta_{\text{env,D}} \ge 0.8\text{ ms}\)；放松 `MIN_BLOCKS` 或增 Deform warp 后收益显著 | 降寄存器占用、调整 warp 配比或拆离静态 SMEM 占用 |
| **B. Raster 长尾 / 木桶空等** | `clock64()` 重叠率与 `wait_R` / `wait_D` 占比；`dt_R` P99/P50；`candidate_aware` 相关性 | 有效重叠率 < 50% 或双向空等占比 > 40%；候选数与真实 `dt_R` 相关性弱 | 打破 1:1 静态 CTA 绑定（如持久化块 + 独立原子队列动态拉取），或基于真实负载重排 |
| **C. 带宽 / LSU / 发射争用** | 双跑膨胀比 \(S_R, S_D\)；`ncu` SOL / Stall / L1-L2 命中率；`reuse` 增益 | \(S_R\) 或 \(S_D \ge 1.25\times\)；且 `ncu` 证实双方撞同一硬件墙（L2/DRAM/LSU/Issue） | 权重复用/共享缓存改造、压缩访存流量，或评估同 SM 异构 CTA 并发上限 |

---

## 7. 验收标准

满足以下全部条件即视为本 Spec 执行完成（适用环境：Thor `sm_110`，`inputs/flame_steak_cam00_5f.pt`）：

1. **过程合规**：每次 GPU 执行前均留存 `nvidia-smi` 空闲确认记录；`git diff` 确认未修改 `csrc/` 下任何 CUDA/C++ 源码，未触碰 `../4DGaussians` 及只读资产目录。
2. **阶段 1–3 数据完整**：
   - 输出 `ptxas -v` 资源与 spill 对比表；
   - 输出 `mode=0/1/2` vs `solo` 5 帧中位数耗时与 \(\Delta_{\text{env,R}}, \Delta_{\text{env,D}}\)；
   - 输出 `clock64()` 全 CTA 耗时分位数、重叠率 / `wait_R` / `wait_D` 占比、`candidate_aware` 相关系数与消融结果，以及双跑争用膨胀比 \(S_R, S_D\)；
   - 输出全部 9 个 `VARIANTS` 的耗时、资源、数值误差（`rgb_diff`、`mlp_diff`）与代表性 `blocks` 扫描表。
3. **阶段 4 完成或明确记录阻塞**：
   - 若 `ncu` 具备权限，产出 4 个目标内核的 SOL、缓存命中率、访存量、IPC 与 Top Stall 对比表；
   - 若因权限受限（`ERR_NVGPUCTRPERM`）无法采集，记录精确报错并给出用户需介入的权限说明，不强行伪造硬件指标。
4. **文档沉淀与索引更新**：
   - 在 `.agents/docs/` 下新建归因报告（建议命名 `.agents/docs/thor-fused-bottleneck-attribution.md`），包含完整测试条件、各阶段汇总表、三大维度定量归因结论及按优先级排序的后续优化建议；
   - 更新 `.agents/index.md` 链接该报告，并按需在 `.agents/tasks/` 记录执行进度与状态。
