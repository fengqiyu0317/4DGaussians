# Thor (`sm_110`) 融合 Kernel 性能瓶颈定量归因报告

- **记录日期**：2026-11-25（Asia/Hong_Kong）
- **对应规范**：[融合 Kernel 性能瓶颈归因实验 Spec](../specs/fused-kernel-bottleneck-attribution.md)（基线 commit `bc43e00`）
- **原始产物路径**：`.cache/attribution/`（含 `stage1_results.json`、`stage2_results.json`、`stage3_results.json`、`stage4_results.json`、`stage4_mem_supplement.json`、`ptxas_probe/*_ptxas.txt`、`ncu/*.ncu-rep` 及各阶段 `nvidia_smi_*.txt` 空闲核验日志）

---

## 1. 核心结论摘要

在 NVIDIA Thor（`sm_110`，20 SMs，CUDA `13.0`，未锁频）上，默认融合核 `tensor_v7_ca` 耗时 `8.301 ms`，相对独立算子串行之和 `8.808 ms`（`solo_raster = 3.909 ms` + `solo_mlp = 4.899 ms`）仅提速 `1.061×`，距零争用下界 `4.899 ms` 存在 **`3.402 ms` 性能缺口**。四阶段定量归因实验给出了明确的硬件级结论：

1. **主瓶颈（维度 C：同 SM 微架构 L1/TEX + LSU/SMEM 数据通路争用，贡献约 `2.28–2.50 ms`，占缺口 `~67%–73%`）**：
   - `ncu` 硬件计数器推翻了“Deform MLP 是 Tensor Core bound、与 Raster 算术管线互补”的假设：**独立 `solo_d` 的 Tensor Core 利用率仅 `7.76%`，而 L1/TEX 缓存吞吐高达 `98.47%`**（`Memory Throughput = 98.06%`，单帧产生 `144.5M` Global Load Sectors 与 `31.7M` Shared Wavefronts）。
   - 同时，独立 `solo_r` 亦消耗 **`73.97%` L1/TEX 吞吐**与 **`70.68%` LSU 管线**（`23.5M` Global Load Sectors + `58.75M` Shared Wavefronts）。
   - 同 SM 融合后，双方在 **L1/TEX + LSU/SMEM** 处正面相撞：`L1/TEX` 锁死在 **`94.81%`**，L1 命中率跌至 `73.68%`，L2 总流量放大 **`+52.6%`**（`1.02 GB → 1.55 GB`）；而 L2 吞吐仅 `21.64%`、L2 命中率高达 `96.17%`，证明瓶颈位于 **SM 内部的 L1/TEX + LSU/SMEM**，而非 L2 或 SoC 统一内存带宽。
   - 按 L1/TEX 吞吐守恒律估算：\(T_{\text{L1,lb}} \approx 3.91 \times 0.7397 + 4.90 \times 0.9847 = 7.72\text{ ms}\)，按实测 `94.81%` 利用率折算为 `8.14 ms`，与实测 `8.30 ms` 高度吻合。
2. **次瓶颈（维度 A：静态资源包络惩罚，临界路径净贡献 `+0.542 ms`，占缺口 `~15.9%`）**：
   - `mode=0/1` 壳内孤立消融表明：\(\Delta_{\text{env,R}} = +0.112\text{ ms}\)，\(\Delta_{\text{env,D}} = +0.542\text{ ms}\)（主要源于 Deform 活跃 warp 从 32 减半至 16 warps/SM，L1/TEX 利用率从 `98.47%` 降至 `91.24%`）。
   - `tensor_v7_ca` 存在轻度寄存器 Spill（`8 B stack frame`，`24 B spill stores / 48 B spill loads`），`ncu` 实测 Local Memory Sectors 仅 `1.56M`（占总访存 sectors `< 1%`），并非主因。
   - **重要新发现**：全部 5 个 `d8` 变体（`r4_d8` / `r8_d8` / `r8_d8_3cta` / `r8_d8_reuse` / `r8_d8_lean`）在 `sm_110` 上均触发了 **`used 16 barriers`**（且 `smem ≈ 40 KB`），导致 `active_blocks_per_sm` 骤降至 **`1`**，性能全面崩塌至 `13.0–20.9 ms`（`0.38–0.61×`）。
3. **非主瓶颈（维度 B：CTA 内时间不对齐与 Raster 长尾空等，贡献约 `0.36–0.58 ms`，占缺口 `~11%–17%`）**：
   - 全 5,440 CTA 片上 `clock64()` 统计显示，有效重叠率高达 **`72.1%`**（远高于 50% 警戒线），双向空等合计 `27.9%`（`wait_D = 20.4%`，`wait_R = 7.5%`）；Raster 长尾 `P99/P50 = 2.19×`。
   - `candidate_aware` 预测准确度高（与真实 `dt_R` 的 Spearman `0.857–0.866`、Pearson `0.887–0.894`，Top-20% 候选早退错配率仅 `1.1%–1.4%`）；关闭 `candidate_aware` 仅增加 `+0.011 ms`；`blocks > 0` 持久化网格均劣于 `blocks=0`。
4. **立即可得的正向验证（`tensor_v7_ca_wide`）**：
   - `tensor_v7_ca_wide` 将 Raster 的 L1/TEX 需求从 `73.97%` 压低至 `48.50%`（Global Load Sectors `-63.4%`，Shared Load Wavefronts `-40.4%`），使融合耗时从 `8.301 ms` 降至 **`6.833 ms`**（5 帧中位数，相对自身 `solo` 之和 `7.977 ms` 提速 **`1.167×`**，相对默认 `tensor_v7_ca` 提速 **`1.215×`**，数值 `0.00e+00` bit-exact），且完美契合 L1/TEX 守恒预测（\(3.07 \times 0.4850 + 4.90 \times 0.9847 = 6.31\text{ ms}\)，按 `94.89%` 折算为 `6.65 ms`）。

---

## 2. 测试条件与合规核验

- **硬件与驱动**：NVIDIA Thor（`aarch64`，`sm_110`，`multiProcessorCount = 20`，`122.82 GiB` 统一内存，Driver `580.00`，CUDA `13.0`）；**未锁 GPU 频率**（`ncu` 观测 SM 频率稳定在 `1.39 GHz`）。
- **软件与输入**：Python `3.10.22`，PyTorch `2.12.0+cu130`，输入快照 `inputs/flame_steak_cam00_5f.pt`（`cam00` 帧 `0, 12, 24, 36, 48`，\(N = 111{,}525\)，分辨率 `1352×1014`，`5,440` Raster tiles，`6,971` Deform tiles，`extra = 1,531`）。
- **计时口径**：CUDA Event 正式计时均采用 `warmup=10, iters=50` 取中位数；`ncu` 使用 `--launch-skip 3 --launch-count 1 --clock-control none` 采集 frame `000` 单次执行。
- **过程合规**：全部 4 个阶段及每次 `ncu` 采集前均执行 `nvidia-smi` 确认无其他计算进程（仅 Xorg/gnome-shell 桌面进程，记录留存于 `.cache/attribution/nvidia_smi_*.txt`）；`csrc/` 源码、`../4DGaussians` 与只读资产目录均保持零修改；全部 `mode=2` 融合配置均验证 `rgb_max_abs_diff = 0.00e+00`、`mlp_max_abs_diff = 0.00e+00`。
- **适用范围**：上述数据与结论适用于 Thor `sm_110` 未锁频条件下 `flame_steak` 单视角负载（\(N \approx 111\text{k}\)，`1352×1014`）；迁移至其他场景规模或离散 HBM GPU 时需重新评估 L1/TEX 与 L2/DRAM 配比。

---

## 3. 阶段 1：静态资源包络与寄存器 Spill（维度 A）

### 3.1 `ptxas -v` 编译资源与 Spill 对比（`sm_110`）

通过独立目录 `.cache/attribution/ptxas_probe/` 执行 `nvcc -c --ptxas-options=-v` 采集（不修改 `.cache/torch_extensions/`），并与 `ext.resources()` / `ext.standalone_resources()` 交叉核对：

| 变体 / 内核符号 | Regs/Thr | Static SMEM (B) | Barriers | Stack (B) | Spill St / Ld (B) | Block Threads | Active CTAs/SM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsplat_raster_standalone`（默认） | 37 | 7,168 | 2 | 0 | 0 / 0 | 256 | 6 |
| `gsplat_raster_standalone_wide` | 40 | 10,240 | 2 | 0 | 0 / 0 | 256 | 6 |
| `gsplat_deform_tensor_v7_standalone` | 44 | 14,952 | 3 | 0 | 0 / 0 | 128 | 8 |
| `tensor_v7_ca`（默认融合） | 40 | 22,124 | 3 | **8** | **24 / 48** | 384 | 4 |
| `tensor_v7_ca_wide_r4_d8` | 40 | 40,044 | **16** | **8** | **4 / 4** | 384 | **1** |
| `tensor_v7_ca_wide_r8_d8` | 50 | 40,044 | **16** | 0 | 0 / 0 | 512 | **1** |
| `tensor_v7_ca_wide_r8_d8_3cta` | 40 | 40,044 | **16** | 0 | 0 / 0 | 512 | **1** |
| `tensor_v7_ca_wide_r8_d8_reuse` | 58 | 40,044 | **16** | 0 | 0 / 0 | 512 | **1** |
| `tensor_v7_ca_wide_r8_d8_lean`（快路径） | 35 | 39,940 | **16** | 0 | 0 / 0 | 512 | **1** |

- **关键观察**：
  1. 默认 `tensor_v7_ca` 虽有 `8 B` 栈帧与 `24 B / 48 B` spill，但实测 Local Memory 仅 `1.56M sectors`（阶段 4 验证），不是瓶颈主体。
  2. 所有 `d8`（`GSPLAT_MIXED_DEFORM_GROUPS=2`）变体的 `barriers` 从 `3` 暴涨至 **`16`**，直接触及 `sm_110` 单 SM 硬件屏障上限（`16 barriers`），使 `Active CTAs/SM` 锁死在 **`1`**。

### 3.2 `tensor_v7_ca` 壳内孤立消融（5 帧，`warmup=10, iters=50`）

| 帧索引 | \(T_{\text{solo,R}}\) | \(T_{\text{shell,R}}\) (`mode=0`) | \(\Delta_{\text{env,R}}\) | \(T_{\text{solo,D}}\) | \(T_{\text{shell,D}}\) (`mode=1`) | \(\Delta_{\text{env,D}}\) | \(T_{\text{shell,lb}}\) | \(T_{\text{fused}}\) (`mode=2`) | 激活侧 Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `000` | 3.908 ms | 4.016 ms | +0.109 ms | 4.899 ms | 5.440 ms | +0.541 ms | 5.440 ms | 8.301 ms | `0.00e+00` |
| `012` | 3.909 ms | 4.021 ms | +0.111 ms | 4.899 ms | 5.445 ms | +0.545 ms | 5.445 ms | 8.301 ms | `0.00e+00` |
| `024` | 3.909 ms | 4.022 ms | +0.113 ms | 4.898 ms | 5.439 ms | +0.542 ms | 5.439 ms | 8.301 ms | `0.00e+00` |
| `036` | 3.912 ms | 4.024 ms | +0.112 ms | 4.901 ms | 5.441 ms | +0.540 ms | 5.441 ms | 8.301 ms | `0.00e+00` |
| `048` | 3.916 ms | 4.028 ms | +0.112 ms | 4.903 ms | 5.441 ms | +0.538 ms | 5.441 ms | 8.304 ms | `0.00e+00` |
| **5 帧中位数** | **3.909 ms** | **4.022 ms** | **+0.112 ms** | **4.899 ms** | **5.441 ms** | **+0.541 ms** | **5.441 ms** | **8.301 ms** | **`0.00e+00`** |

- **结论**：静态包络对 Raster 影响极小（`+2.9%`），对 Deform 造成 `+0.541 ms`（`+11.0%`）退化，将理论下界从 `4.899 ms` 推高至 `5.441 ms`。剩余 **`2.860 ms`**（`8.301 - 5.441`）完全来自维度 B 与维度 C。

---

## 4. 阶段 2：CTA 内时间重叠、Raster 长尾与宏观争用（维度 B & C 预判）

固定 `tensor_v7_ca`、`blocks=0`，对全部 5 帧执行 `profile=True` 片上 `clock64()` 采样及 `profile=False` 的 `candidate_aware` 消融（5 帧结果高度稳定）。

### 4.1 跨帧聚合重叠率、`candidate_aware` 消融与争用膨胀比

| 帧索引 | `CA=True` 耗时 | `CA=False` 耗时 | `CA=True` 重叠 / `wait_R` / `wait_D` | `CA=False` 重叠 / `wait_R` / `wait_D` | \(S_R\) (P50 / P90 / 加权) | \(S_D\) (P50 / P90 / 加权) |
| --- | ---: | ---: | --- | --- | --- | --- |
| `000` | 8.296 ms | 8.307 ms | **72.1%** / 7.5% / 20.4% | 68.2% / 9.6% / 22.2% | **1.407 / 1.667 / 1.401** | **1.200 / 1.420 / 1.197** |
| `012` | 8.299 ms | 8.310 ms | 72.0% / 7.5% / 20.5% | 68.2% / 9.5% / 22.3% | 1.405 / 1.655 / 1.395 | 1.196 / 1.414 / 1.195 |
| `024` | 8.299 ms | 8.311 ms | 72.1% / 7.6% / 20.4% | 68.3% / 9.6% / 22.1% | 1.401 / 1.667 / 1.397 | 1.197 / 1.415 / 1.195 |
| `036` | 8.302 ms | 8.311 ms | 72.1% / 7.5% / 20.4% | 68.2% / 9.6% / 22.2% | 1.403 / 1.662 / 1.395 | 1.196 / 1.427 / 1.195 |
| `048` | 8.308 ms | 8.316 ms | 72.2% / 7.5% / 20.3% | 68.4% / 9.6% / 22.0% | 1.400 / 1.667 / 1.396 | 1.198 / 1.425 / 1.197 |

- 所有 5 帧上 `CA=False` 数值均 bit-exact（`rgb_diff = 0.00e+00`, `mlp_diff = 0.00e+00`）。

### 4.2 Frame `000` 全 CTA `clock64()` 周期分布（`CA=True`，5,440 CTAs）

| 指标 / 子集 | 数量 | Min | P25 | P50 | P75 | P90 | P95 | P99 | Max | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dt_R` (全部 `mode=2`) | 5,440 | 45,750 | 102,704 | 127,048 | 167,409 | 212,354 | 234,360 | 277,887 | 425,321 | 138,715 |
| `dt_D` (全部 `mode=2`) | 5,440 | 68,469 | 126,014 | 139,002 | 214,434 | 242,040 | 252,016 | 268,842 | 292,211 | 161,184 |
| `cta_span` (全部 `mode=2`) | 5,440 | 68,533 | 132,276 | 154,783 | 223,669 | 246,747 | 258,081 | 283,762 | 425,321 | 174,288 |
| `dt_R` (`deform_tiles == 1`) | 3,909 | 45,750 | 100,405 | 121,877 | 156,603 | 199,811 | 220,725 | 255,774 | 341,302 | 132,151 |
| `dt_D` (`deform_tiles == 1`) | 3,909 | 68,469 | 121,586 | 131,898 | 141,785 | 152,905 | 160,574 | 173,843 | 197,214 | 132,215 |
| `cta_span` (`deform_tiles == 1`) | 3,909 | 68,533 | 127,131 | 139,894 | 162,002 | 199,818 | 220,745 | 255,778 | 341,309 | 149,089 |
| `dt_R` (`deform_tiles == 2`) | 1,531 | 46,982 | 110,525 | 143,410 | 196,494 | 236,804 | 259,403 | 317,317 | 425,321 | 155,474 |
| `dt_D` (`deform_tiles == 2`) | 1,531 | 116,905 | 223,707 | 234,579 | 247,537 | 258,929 | 266,192 | 279,756 | 292,211 | 235,148 |
| `cta_span` (`deform_tiles == 2`) | 1,531 | 116,912 | 225,092 | 237,038 | 250,593 | 264,657 | 275,225 | 317,753 | 425,321 | 238,626 |
| `dt_R` (孤立 `mode=0`) | 5,440 | 32,561 | 74,430 | 92,073 | 119,095 | 148,264 | 162,517 | 192,804 | 279,889 | 99,045 |
| `dt_D` (孤立 `mode=1`) | 5,440 | 85,893 | 104,467 | 107,202 | 202,935 | 211,120 | 213,770 | 218,351 | 228,096 | 134,691 |

### 4.3 `candidate_aware` 预测准确度（Frame `000`）

- 候选高斯数 `out[9][:, 3]` vs 实测 `dt_R`（`mode=0`）：**Spearman = `0.857`**，**Pearson = `0.887`**（`mode=2`：Spearman = `0.863`，Pearson = `0.891`）。
- Top-20% 候选数（\(\ge 338\)，共 `1,093` 个 tile）中，实际 `dt_R` 低于 P50（早退错配）的比例仅 **`1.37%`**（低于 P80 的比例为 `20.1%`）。
- **结论**：CTA 内部时间对齐良好（`deform=1` 组中 `dt_R` 均值 `132.2k` 与 `dt_D` 均值 `132.2k` 几乎相等；`wait_D=20.4%` 主要来自 `deform=2` 组中 1,531 个双倍 Deform tile）。但一旦双跑，**Raster 周期膨胀 `1.40×`、Deform 周期膨胀 `1.20×`**，明确指向维度 C 的强微架构争用。

---

## 5. 阶段 3：全量 `VARIANTS` 矩阵与 `blocks` 敏感度扫描

### 5.1 全部 9 个 `VARIANTS` 对比（Frame `000`，`blocks=0, candidate_aware=True, warmup=10, iters=50`）

| 变体 | Regs / SMEM / Thr / CTAs/SM | `fused` (`mode=2`) | `solo_R` | `solo_D` | `solo` 之和 | 融合加速比 | `mode=0` (\(\Delta_{\text{env,R}}\)) | `mode=1` (\(\Delta_{\text{env,D}}\)) | `rgb / mlp diff` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`tensor_v7_ca_wide`** | `40 / 25,196 B / 384 / 4` | **6.831 ms** | 3.077 ms | 4.901 ms | 7.978 ms | **1.168×** | 3.135 ms (+0.060) | 5.443 ms (+0.545) | `0.0 / 0.0` |
| `tensor_v7_ca_wide_r4` | `64 / 25,196 B / 256 / 4` | 7.299 ms | 3.077 ms | 4.902 ms | 7.979 ms | 1.093× | — | — | `0.0 / 0.0` |
| `tensor_v7_ca_wide_r6` | `48 / 25,196 B / 320 / 4` | 7.319 ms | 3.078 ms | 4.900 ms | 7.978 ms | 1.090× | — | — | `0.0 / 0.0` |
| `tensor_v7_ca`（默认） | `40 / 22,124 B / 384 / 4` | 8.299 ms | 3.906 ms | 4.901 ms | 8.807 ms | 1.061× | 4.017 ms (+0.112) | 5.440 ms (+0.539) | `0.0 / 0.0` |
| `tensor_v7_ca_wide_r8_d8_3cta` | `40 / 40,044 B / 512 / 1` | 13.020 ms | 3.077 ms | 4.902 ms | 7.979 ms | 0.613× | 8.991 ms (+5.914) | 11.374 ms (+6.472) | `0.0 / 0.0` |
| `tensor_v7_ca_wide_r8_d8` | `50 / 40,044 B / 512 / 1` | 14.173 ms | 3.077 ms | 4.904 ms | 7.981 ms | 0.563× | 8.935 ms (+5.858) | 12.954 ms (+8.050) | `0.0 / 0.0` |
| `tensor_v7_ca_wide_r8_d8_reuse` | `58 / 40,044 B / 512 / 1` | 15.570 ms | 3.076 ms | 4.902 ms | 7.978 ms | 0.512× | 9.059 ms (+5.983) | 13.916 ms (+9.014) | `0.0 / 0.0` |
| `tensor_v7_ca_wide_r8_d8_lean` | `35 / 39,940 B / 512 / 1` | 19.220 ms | 3.079 ms | 4.901 ms | 7.980 ms | 0.415× | 9.059 ms (+5.981)\* | 13.918 ms (+9.018)\* | `0.0 / 0.0` |
| `tensor_v7_ca_wide_r4_d8` | `40 / 40,044 B / 384 / 1` | 20.882 ms | 3.076 ms | 4.900 ms | 7.976 ms | 0.382× | 19.960 ms (+16.884) | 10.352 ms (+5.451) | `0.0 / 0.0` |

*\*注：`tensor_v7_ca_wide_r8_d8_lean` 在 `mode=0/1` 下回退至常规 `reuse` 内核，故其 `mode=0/1` 耗时与 `r8_d8_reuse` 一致。*

- **Top-3 + 默认变体 5 帧中位数复核**：
  - `tensor_v7_ca_wide`：`fused = 6.833 ms`、`solo_sum = 7.977 ms`、`speedup = 1.167×`
  - `tensor_v7_ca_wide_r4`：`fused = 7.297 ms`、`solo_sum = 7.977 ms`、`speedup = 1.093×`
  - `tensor_v7_ca_wide_r6`：`fused = 7.317 ms`、`solo_sum = 7.983 ms`、`speedup = 1.091×`
  - `tensor_v7_ca`：`fused = 8.311 ms`、`solo_sum = 8.828 ms`、`speedup = 1.062×`
- **关键对照组洞察**：
  - `r8_d8` vs `r8_d8_3cta` vs `r8_d8_reuse`：由于 `16 barriers` 将三者全部锁死在 **`1 CTA/SM`**，放宽 `MIN_BLOCKS` 或开启 `REUSE_WEIGHTS` 均被低 Occupancy 掩盖（`r8_d8_3cta` 因 `BACKBONE_UNROLL=8` 仅小幅优于 `r8_d8`：`13.02` vs `14.17 ms`）。
  - `d4` vs `d8`：在 `d4` 系列维持 `4 CTA/SM` 时，`tensor_v7_ca_wide`（8 Raster + 4 Deform）显著优于 `r6` / `r4`，说明当前需要保持足够 Raster 吞吐与 `4 CTA/SM` 占用率。

### 5.2 `blocks > 0` 网格规模扫描（Frame `000`，Thor \(N_{\text{SM}} = 20\)）

| 变体 | `blocks = 0` (`5,440`, `CA=True`) | `blocks = 40` (`2 N_SM`, `CA=False`) | `blocks = 80` (`4 N_SM`, `CA=False`) | `blocks = 160` (`8 N_SM`, `CA=False`) | 数值 Diff |
| --- | ---: | ---: | ---: | ---: | --- |
| `tensor_v7_ca` | **8.302 ms** (`1.062×`) | 9.680 ms (`0.916×`) | 8.914 ms (`0.989×`) | 8.682 ms (`1.016×`) | `0.00e+00` |
| `tensor_v7_ca_wide` | **6.840 ms** (`1.168×`) | 8.559 ms (`0.933×`) | 7.423 ms (`1.076×`) | 7.310 ms (`1.092×`) | `0.00e+00` |

- `blocks > 0` 持久化网格在所有档位上均劣于 `blocks = 0`（尤其 `2 N_SM = 40` 无法填满 20 SM × 4 CTA/SM = 80 常驻槽位，且关闭了 `candidate_aware`）。

---

## 6. 阶段 4：`ncu` 底层微架构硬件计数器剖析（维度 C）

Thor 具备无 `sudo` 采集 `ncu` 硬件计数器权限（`Version 2025.3.0.0`，`--clock-control none`，SM 频率 `1.39 GHz`）。对 frame `000` 的 7 个目标内核采集完整 `SpeedOfLight / ComputeWorkloadAnalysis / MemoryWorkloadAnalysis / SchedulerStats / WarpStateStats / Occupancy` 及 Local/Global/Shared/L2 Sectors。

### 6.1 SOL、算术管线、发射与占用率对比

| 指标 | `solo_r` | `solo_d` | `fused_ca` (`m0`) | `fused_ca` (`m1`) | **`fused_ca` (`m2`)** | `solo_r_wide` | **`fused_wide` (`m2`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Duration (ms) | 3.91 | 4.90 | 4.03 | 5.48 | **8.32** | 3.07 | **6.85** |
| **Memory Throughput (%)** | **73.19** | **98.06** | 71.13 | 90.13 | **94.13** | **48.09** | **94.12** |
| **L1/TEX Throughput (%)** | **73.97** | **98.47** | 71.92 | 91.24 | **94.81** | **48.50** | **94.89** |
| L2 Cache Throughput (%) | 8.22 | 18.07 | 8.14 | 8.81 | 21.64 | 11.35 | 22.52 |
| Compute (SM) Throughput (%) | 86.56 | 32.40 | 84.28 | 30.62 | 54.12 | 91.22 | 57.29 |
| Tensor Pipe Active (%) | 0.00 | **7.76** | 0.00 | 6.99 | **4.58** | 0.00 | **5.57** |
| FMA Pipe Active (%) | 36.10 | 5.14 | 35.12 | 5.43 | 20.49 | 41.03 | 23.31 |
| XU (SFU) Pipe (%) | 17.13 | 0.00 | 16.62 | 0.07 | 8.06 | 21.75 | 9.80 |
| **LSU Pipe (%)** | **70.68** | **32.53** | 68.61 | 31.00 | **53.38** | **27.67** | **37.07** |
| Achieved Occupancy (%) | 99.10 | 66.26 | 83.08 | 41.21 | 87.06 | 99.28 | 78.95 |
| Active Warps / Scheduler | 11.89 | 7.95 | 9.96 | 4.94 | 10.43 | 11.91 | 9.46 |
| Eligible Warps / Scheduler | 4.51 | **0.35** | 3.34 | 0.29 | 1.43 | 4.77 | 1.32 |
| Issued Warp / Scheduler (IPC) | 0.87 | **0.21** | 0.85 | 0.21 | 0.55 | 0.92 | 0.58 |
| Executed IPC Active (SM) | 3.50 | 0.85 | 3.41 | 0.83 | 2.18 | 3.68 | 2.31 |

### 6.2 缓存命中率、访存扇区与 Shared Memory 冲突

| 指标 | `solo_r` | `solo_d` | **`fused_ca` (`m2`)** | `solo_r_wide` | **`fused_wide` (`m2`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **L1/TEX Hit Rate (%)** | 79.43 | 83.91 | **73.68** | 46.94 | **75.29** |
| **L2 Hit Rate (%)** | 84.51 | 95.98 | **96.17** | 86.08 | **94.54** |
| Local Mem Sectors (Ld / St) | 0 / 0 | 0 / 0 | **892K / 669K** | 0 / 0 | **892K / 669K** |
| Global Mem Sectors (Ld / St) | 23.53M / 3.08M | **144.54M** / 0.95M | 168.11M / 4.03M | **8.61M** / 3.08M | 153.20M / 4.03M |
| SMEM Wavefronts (Ld / St) | **58.42M** / 0.33M | 23.09M / **8.58M** | 82.11M / 8.89M | **34.80M** / 0.44M | 58.40M / 9.01M |
| SMEM Bank Conflicts (Ld / St) | 26.6K / 13.2K | 34.1K / **2.68M** | 634.5K / **2.68M** | 23.9K / 5.2K | 546.0K / **2.68M** |
| **L2 Total Bytes (`lts__t_bytes`)** | 237.7 MB | 780.0 MB | **1,553.1 MB (+52.6%)** | 262.1 MB | **1,356.3 MB (+30.2%)** |
| DRAM Counters (`dram__*`) | n/a（SoC 统一内存） | n/a | n/a | n/a | n/a |

### 6.3 Top-5 Warp Stall Reasons（cycles / issued instruction）

| 内核 | Warp Cycles/Inst | #1 Stall | #2 Stall | #3 Stall | #4 Stall | #5 Stall |
| --- | ---: | --- | --- | --- | --- | --- |
| `solo_r` | 13.59 | `not_selected` (4.16) | `wait` (2.77) | `long_scoreboard` (1.43) | `barrier` (1.35) | `short_scoreboard` (1.12) |
| `solo_d` | **37.40** | **`long_scoreboard` (17.21)** | `barrier` (5.94) | **`mio_throttle` (4.71)** | `short_scoreboard` (4.59) | `wait` (2.17) |
| `fused_ca` (`m2`) | 19.13 | **`long_scoreboard` (4.05)** | **`short_scoreboard` (3.31)** | **`mio_throttle` (3.03)** | `wait` (2.61) | `barrier` (2.29) |
| `solo_r_wide` | 12.94 | `not_selected` (4.17) | `wait` (2.53) | `short_scoreboard` (1.70) | `barrier` (1.43) | `math_pipe_throttle` (0.98) |
| `fused_wide` (`m2`) | 16.38 | **`short_scoreboard` (4.35)** | **`long_scoreboard` (3.56)** | `wait` (2.49) | `barrier` (1.96) | `not_selected` (1.27) |

- **微架构根因钉死**：
  1. `solo_d` 的 `long_scoreboard = 17.21` 与 `mio_throttle = 4.71`、叠加 `98.47%` L1/TEX 占用和 `2.68M` SMEM Store Bank Conflicts，说明 Deform MLP 在小批量 \(M=16\) 下几乎完全卡在 **L1/TEX 读权重与 SMEM 写队列**，Tensor Core 空转率超 `92%`。
  2. `fused_ca` (`m2`) 中 `mio_throttle` 飙升至 `3.03`、`long_scoreboard = 4.05`、`short_scoreboard = 3.31`，而 `fused_wide` (`m2`) 因 Raster 的 LSU/SMEM 压力大减，`mio_throttle` 骤降至 `0.75`，耗时立刻缩短 `1.47 ms`。

---

## 7. 归因综合判定矩阵与 `3.40 ms` 缺口拆解

### 7.1 三维度主次判定

| 维度 | 判定等级 | 缺口贡献估算 | 核心观测证据 |
| --- | --- | ---: | --- |
| **C. 微架构动态争用（L1/TEX + LSU/SMEM）** | **主瓶颈（Primary）** | **~2.28–2.50 ms（~67%–73%）** | \(S_R = 1.401\times\)、\(S_D = 1.197\times\)；`solo_d` 单独占 `98.47%` L1/TEX，`solo_r` 占 `73.97%` L1/TEX / `70.68%` LSU；融合后锁死在 `94.81%` L1/TEX、L2 流量暴增 `+52.6%`；`wide` 降低 Raster L1/TEX 后直接提速 `1.47 ms` |
| **A. 静态资源包络 / Spill** | **次瓶颈（Secondary）** | **+0.542 ms（~15.9%）** | \(\Delta_{\text{env,D}} = +0.541\text{ ms}\)（Deform 活跃 warp 32→16），\(\Delta_{\text{env,R}} = +0.112\text{ ms}\)；Spill 仅 `8 B` / `<1%` sectors；另发现 `d8` 变体因 `16 barriers` 坠落至 `1 CTA/SM` |
| **B. Raster 长尾 / 木桶空等** | **非主瓶颈（Minor）** | **~0.36–0.58 ms（~11%–17%）** | CTA 内有效重叠率高达 `72.1%`，双向空等仅 `27.9%`（`wait_D=20.4%`, `wait_R=7.5%`）；`dt_R` `P99/P50=2.19×`；`candidate_aware` Spearman=`0.86` 且消融差仅 `0.011 ms`；`blocks>0` 全部更慢 |

### 7.2 下一阶段优化优先级建议

1. **P0（最高优先级，直击维度 C — 削减 Deform MLP 的 L1/TEX 访存总量）**：
   - 将 Deform MLP 权重从每 tile 重复走 L1/TEX 改为**跨多 tile 片上权重复用（寄存器/SMEM 常驻）**或增大单次 WMMA 批大小 \(M\)，目标是将 `solo_d` 的 `144.5M` Global Load Sectors 与 `98.5%` L1/TEX 占用大幅压低（降到 `< 40%`），释放 Tensor Core 算力并给 Raster 腾出 L1/TEX 带宽。
   - 同步修复 `solo_d` 的 `2.68M` Shared Memory Store Bank Conflicts（SMEM padding / swizzle 布局）。
   - **实施约束**：不要沿用当前 `d8_reuse` 的 16-barrier 结构；应在 **`d4`（4 Deform warps，`3 barriers`，维持 `4 CTA/SM`）** 或 `barriers <= 8` 的前提下实现权重复用。
2. **P1（立即可落地的零风险收益 — 切换基线至 `tensor_v7_ca_wide`）**：
   - `tensor_v7_ca_wide` 已经过 5 帧 bit-exact 验证，将融合耗时从 `8.30 ms` 降至 **`6.83 ms`**（`-1.47 ms`），建议作为后续优化的新基线变体。
3. **P2（解除 `d8` 变体的 `16 barriers` 占用率悬崖）**：
   - 定位 `GSPLAT_MIXED_DEFORM_GROUPS=2` 编译出 `16 barriers` 的代码根因，将屏障数降至 `<= 4` 且静态 SMEM 压至 `<= 32 KB` 以恢复 `3–4 CTA/SM`，再重新评估 `d8` + `reuse` 的上限。
4. **P3（后续再议 — 维度 B 调度优化）**：
   - 仅在 P0 解除 L1/TEX 墙、融合不再受限于 `94.8%` L1/TEX 吞吐后，再针对 `deform=2` 组造成的 `20.4%` `wait_D` 考虑打破 1:1 静态 CTA 绑定（动态原子队列）。
