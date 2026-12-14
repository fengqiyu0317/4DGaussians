# 多模型 Deform 计算流程、基线结果、瓶颈分析与优化方案

> 本文档覆盖 `gsplat-ca-bench` 的三类 Dynamic 3DGS 模型：**4DGaussians**、**E-D3DGS** 与 **Deformable-3D-Gaussians**，横向对比其 Deform 计算流、Serial vs Fused 实测数据、硬件瓶颈与优化策略。4DGS 完整历史数据见 [archive/deform-v8-solo-results.md](archive/deform-v8-solo-results.md) 与 [archive/fused-kernel-deform-dataflow-options.md](archive/fused-kernel-deform-dataflow-options.md)；多模型评估进度跟踪见 [tasks/multi-model-deform-eval.md](../tasks/multi-model-deform-eval.md)。

---

## 1. 三模型 Deform 计算流程与复杂度横向对比

| 维度 | `4DGaussians`（DyNeRF） | `E-D3DGS`（DyNeRF `flame_steak`） | `Deformable-3D-Gaussians`（Blender） |
| --- | --- | --- | --- |
| **上游论文 / 仓库** | CVPR 2024 (`hustvl/4DGaussians`) | ECCV 2024 (`JeongminB/E-D3DGS`, `fengqiyu0317/E-D3DGS`) | CVPR 2024 (`ingra14m/Deformable-3D-Gaussians`, `fengqiyu0317/Deformable-3D-Gaussians`) |
| **输入编码 / 前缀** | 12 平面 HexPlane 双线性查表 → `32-d` 特征 | 32-d Per-Gaussian Emb + 256-d 可学习时间表（拆出 `time_prefix` 后每帧算 1 次） | 10 频 xyz Sin/Cos PE (`63-d`) + 2 层 `timenet` (`13→256→30`) → `93-d`（对齐至 `96-d`） |
| **MLP 主干与分支** | 单分支：`Linear(32→128)` + 5 个 2 层头（`128→128→{3,3,4,1,48}`） | **Coarse + Fine 双独立分支**，每支同构于 4DGS DyNeRF（残差相加后激活） | **8 层宽 256 深 MLP**（`D=8, W=256`, `skip@4` 拼 `[feat(93), h4(256)]→349`） |
| **输出维度与激活** | `59-d`（`d_xyz/d_scale/d_rot/d_opac/d_sh`） | `59-d` + 原地 `exp(scales)` / `normalize(rot)` / `sigmoid(opac)` | `10-d` 线性头（`d_xyz:3, d_rot:4, d_scale:3`） |
| **单高斯 MACs / FLOPs** | `93.6k` MACs（`~187.1 kFLOPs`，`1.0×`） | 拆前缀后 `187.1k` MACs（`~374.3 kFLOPs`，**`2.0×`**；原始未拆 `2.7×`） | `508.9k` MACs（`~1.02 MFLOPs`，**`5.4×`**） |
| **FP16 权重总量** | `~187 KB`（Backbone FP32 时 `~202 KB`） | `~374 KB`（双分支翻倍） | **`~1.02 MB`**（FP32 约 `2.04 MB`） |
| **片外激活敏感度（\(N=111{,}525\)）** | 浅层 3 级 | 5 头合并 `[N,640]` FP16 达 `136 MB`（超 Thor 32 MB L2） | 7 层 `[N,256]` FP16 每层 `54.5 MB`（全超 Thor 32 MB L2） |

---

## 2. Model 1：4DGaussians（DyNeRF `W=128`, 5 Heads）

### 2.1 基线瓶颈（Thor `sm_110`, \(N=111{,}525\)）
- 原 `v7` 融合基线中的独立 `solo_d`（`M=16`, `128 threads`, `44 regs`, `14,952 B SMEM`）耗时 **`4.900 ms`**。
- `ncu` 实锤其**并非 Tensor Core bound**（`Tensor Active = 7.76%`），而是完全锁死在 **SM 内部 L1/TEX 墙（`98.47%`，`L1_eq = 4.82 ms-eq`）**：
  - 小行块 `M=16` 使每个 `16×128` micro-tile 都要重读全部权重，产生 **`144.54M`** Global Load Sectors 与 `780.0 MB` L2 流量；
  - 写回 SMEM 存在严重的 bank conflict（**`2.68M`** SMEM Store Bank Conflicts），推高 `mio_throttle (4.71)` 与 `short_scoreboard (4.59)`。

### 2.2 v8 优化方案（`csrc/include/deform_mlp_v8_device.cuh`）
1. **方案 3 大行块 Activation-Stationary（`M=32 / 64`）+ 跨 micro-tile 寄存器级 `4×` 权重复用**：在单 tile 内将 `M=64`（4 个 `16`-row micro-tiles）常驻 SMEM，外层加载一份权重片段到寄存器后连续复用于全部 4 个 micro-tile，把 Global Load Sectors 直接压缩至 `1/4`。
2. **无冲突 SMEM 布局与直接寄存器尾写回**：采用 `stride = 136` half（`kDeformActStride`）实现零 bank conflict 的 `half2` 写回与 `ldmatrix.m8n8.x4` 加载；union 复用 `features/hidden` 控 SMEM；Tail 阶段在寄存器内完成累加直接写回全局内存，省去尾层 SMEM 往返与多余 barrier。
3. **多精度 Backbone Trait**：支持 `FP32`（严格 `0.00e+00` bit-exact）、`FP16 WMMA`、`BF16 WMMA` 三档。
4. **协同 `8D` 扩展（`DeformWarps = 8`, `bar = 3`）**：8 个 Deform warps 共享单份 `DeformScratchV8`，对比 `kRowSplit`（行切分，牺牲权重复用至 `2×`）与 **`kColSplit`（列切分，保完整 `4×` 权重复用）**，实测 `kColSplit` 全面胜出。
5. **备选方案 4（Per-CTA 私有 L2 Chunk 缓冲）**：在 4DGS 浅层网络上因方案 3 已将 L1/TEX 压穿且无额外 L2 激活读写而暂缓；但对权重超 L1 的深层 MLP 具备架构参考价值。

### 2.3 Thor（`sm_110`）实测结果
- **测试条件**：NVIDIA Thor（`sm_110`, 20 SMs, CUDA `13.0`, 未锁频），`inputs/flame_steak_cam00_5f.pt`（5 帧，\(N = 111{,}525\)），`warmup=10, iters=50`，相对原 `v7 solo_d`（`4.900 ms`）。

| 变体 | 精度 / 形态 | `M` | 5 帧中位数 | vs `v7` | Regs / SMEM / Spill | Global Ld | L2 Bytes | L1/TEX (`L1_eq`) | Tensor% | `ref_mlp_max` / `rmse` |
| --- | :---: | :---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | :---: |
| `v7 solo_d`（基线） | FP32 / 4D | 16 | 4.900 ms | 1.00× | `44 / 15.0 KB / 0 B` | `144.54 M` | `780.0 MB` | `98.5% (4.82 ms)` | 7.76% | `0.00e+00 / 0.00e+00` |
| `deform_v8_m32_fp32` | FP32 / 4D | 32 | 2.999 ms | 1.63× | `48 / 17.5 KB / 0 B` | `48.47 M` | `504.7 MB` | `95.3% (2.86 ms)` | 11.97% | **`0.00e+00 / 0.00e+00`** |
| `deform_v8_m64_fp32` | FP32 / 4D | 64 | 2.437 ms | 2.01× | `80 / 34.9 KB / 0 B` | — | — | — | — | **`0.00e+00 / 0.00e+00`** |
| `deform_v8_m32_fp16` | FP16 / 4D | 32 | 2.612 ms | 1.88× | `48 / 17.5 KB / 0 B` | `43.17 M` | `130.2 MB` | `89.4% (2.33 ms)` | 14.50% | `1.13e-02 / 3.97e-05` |
| `deform_v8_m64_fp16` | FP16 / 4D | 64 | 1.932 ms | 2.54× | `95 / 34.9 KB / 0 B` | **`21.81 M`** | **`113.7 MB`** | **`80.3% (1.55 ms)`** | **19.63%** | `1.13e-02 / 3.97e-05` |
| `v8 8D kColSplit (FP32)` | FP32 / 8D | 64 | **2.311 ms** | **2.12×** | `64 / 34.9 KB / 0 B` | — | — | — | — | **`0.00e+00 / 0.00e+00`** |
| `v8 8D kColSplit (FP16)` | FP16 / 8D | 64 | **1.731 ms** | **2.83×** | `64 / 34.9 KB / 0 B` | — | — | — | — | `1.13e-02 / 3.97e-05` |

- **精度选型结论**：`BF16 WMMA` 与 `FP16 WMMA` 耗时完全一致（`1.931` vs `1.932 ms`），但 `FP16` 的整体与分头 RMSE 均优于 `BF16` 约 **4.5×**（`3.97e-05` vs `1.81e-04`），低精度统一首选 **`FP16 WMMA`**。

---

## 3. Model 2：E-D3DGS（DyNeRF `W=128, D=1`, Coarse + Fine 双分支）

### 3.1 计算流与评测变体定义
- **Serial 路径（已实测）**：
  - `ed3dgs_serial_raw_{fp32,fp16}`：上游朴素串行（采样 256-d 时间向量 → 扩增拼接 `[N, 288]` → `Linear(288→128)` + 5 独立头 × 2 分支 + FP32 残差激活）；
  - `ed3dgs_serial_prefix_{fp32,fp16}`：将共享 `W_time @ temporal + b` 提至每帧 1 次得到 `frame_bias [2, 128]`，每高斯仅跑 `Linear(32→128) + frame_bias` + 5 独立头 × 2 分支；
  - `ed3dgs_serial_merged_h1_fp16`：在 `prefix` 基础上将每支 5 个 `128→128` 头合并为单个 `Linear(128→640)` GEMM 后按列切分送入 5 个 tail。
- **Fused 路径（已实测，`csrc/include/deform_ed3dgs_device.cuh`）**：
  - `ed3dgs_fused_v2_m{16,32,64}`：复现 `fengqiyu0317/E-D3DGS` 单核双分支架构（`128 threads`, FP16 WMMA + 标准 SM80+ 内联 PTX `cp.async.cg.shared.global` 双缓冲第一层头权重，单核跑完 Coarse + Fine + 残差激活）并扫描 `M ∈ {16, 32, 64}` 寻找最优块大小；
  - `ed3dgs_fused_v8_split_{m32_fp16_d4, m64_fp16_d4, m64_fp16_d8c, m64_fp32_d8c}`：零改动复用 `deform_mlp_v8_device.cuh` 连续跑 Coarse/Fine 两趟单分支 + `float4` 合并访存残差激活核 `ed3dgs_residual_activate_kernel`（量化“单支 `187 KB` 保 L1 驻留与 FP32 WMMA 累加精度” vs “59 维中间残差写回税”）。

### 3.2 Thor（`sm_110`）Serial 基线实测与 `ncu` 归因
- **测试条件**：Thor `sm_110`（20 SMs, CUDA `13.0`, 未锁频, 空闲 `0%`），\(N = 111{,}525\)（对齐 `flame_steak_cam00_5f.pt`），`seed=42`，`warmup=10, iters=50`，`allow_tf32=False`，`allow_fp16_reduced_precision_reduction=False`；`ncu --clock-control none --nvtx`（以 `lts__t_sectors_lookup_miss.sum × 32 B` 统计片外 LPDDR5X 流量）。

| Variant | Precision | Eager (ms) | Graph (ms) | MaxAbs vs FP32 | RMSE vs FP32 | `ncu` Sum / SM% / Ten% / L1% (`L1_eq`) | L2 Hit% / Total / **Off-L2 Miss** (`Eff BW`) |
| --- | :---: | ---: | ---: | ---: | ---: | --- | --- |
| `ed3dgs_serial_raw_fp32` | FP32 | 33.1929 | 32.4086 | `0.000e+00` | `0.000e+00` | — | — |
| `ed3dgs_serial_raw_fp16` | FP16 (FP32 acc) | 11.5455 | 11.3847 | `2.103e-04` | `2.756e-05` | — | — |
| `ed3dgs_serial_prefix_fp32` | FP32 | 25.8980 | 25.8851 | `2.384e-07` | `1.279e-08` | — | — |
| **`ed3dgs_serial_prefix_fp16`** | FP16 (FP32 acc) | 9.5866 | **9.0240** | `2.146e-04` | `2.758e-05` | `8.92 ms` / `19.3%` / `6.47%` / `29.7%` (`2.65 ms`) | `5.7%` / `1,891 MB` / **`1,790 MB`** (**`200.7 GB/s`**) |
| `ed3dgs_serial_merged_h1_fp16` | FP16 (FP32 acc) | 9.8256 | 9.8501 | `2.146e-04` | `2.758e-05` | `9.85 ms` / `17.5%` / `5.85%` / `27.0%` (`2.65 ms`) | `10.8%` / `1,886 MB` / `1,660 MB` (`168.6 GB/s`) |

**关键瓶颈发现**：
1. **片外 LPDDR5X 带宽完全打满**：`ed3dgs_serial_prefix_fp16` 67 个 kernel 合计穿透 L2 高达 **`1.79 GB`**（有效带宽 `200.7 GB/s` 顶死 Thor 带宽墙），而 Tensor Core 仅利用 `6.47%`；按类别拆解：**GEMM `5.09 ms`（`898 MB` miss）+ ReLU/Cast `2.55 ms`（`655 MB` miss）+ Residual/Act `1.24 ms`（`237 MB` miss）**。
2. **合并头反致退化（`+0.83 ms`）**：`ed3dgs_serial_merged_h1_fp16` 的 `[111525, 640]` FP16 激活达 `136 MB`（超 Thor 32 MB L2 达 `4.25×`），独立 ReLU 每次穿透 `272 MB`（L2 hit `0.1%`），且 `split(128)` 非连续切片使后续 10 个 tail GEMM 从 `0.27–0.32 ms` 慢至 `0.33–0.41 ms`。
3. **拆出时间前缀收益稳定**：`raw → prefix` 节省 `-20.1%`（FP32）与 `-20.7%`（FP16 Graph）。

### 3.3 Thor（`sm_110`）Fused 路径实测与 `ncu` 归因
- **测试条件**：同 §3.2（Thor `sm_110`, \(N = 111{,}525\), `seed=42`, `warmup=10, iters=50`, 未锁频）；全部 7 组变体通过 `ptxas -v`（含同步核严格 `barriers == 3`，`residual_activate` 为 `0`）与 FP32 参考数值校验（无 NaN/Inf）；产物见 `.cache/multi_model_eval/step2_3_fused.json` 与 `ncu_step2_3/`。

| Variant | Prec | Graph (ms) | vs Serial (`9.02`) | MaxAbs / RMSE | Regs / SMEM / Loc / CTA | `ncu` Dur / SM% / Ten% / L1% (`L1_eq`) | L1Hit% / L2Hit% / L2 MB / **Off-L2 Miss** / GLd / SBank / Occ% |
| --- | :---: | ---: | ---: | :---: | :---: | --- | --- |
| `ed3dgs_fused_v2_m16`（上游默认） | FP16 WMMA | 5.9338 | 1.52× | `3.51e-4 / 4.33e-5` | `40 / 18.9 KB / 8 B / 8` | `6.00 ms` / `31.8%` / `13.1%` / `72.3%` (`4.34 ms`) | `26.0%` / `97.1%` / `2,473 MB` / **`64.0 MB`** / `108.0M` / `30.3M` / `66.2%` |
| **`ed3dgs_fused_v2_m32`**（**v2 最优**） | FP16 WMMA | **3.9112** | **2.31×** | `3.51e-4 / 4.33e-5` | `48 / 37.9 KB / 0 B / 6` | **`3.96 ms`** / `34.7%` / `19.9%` / `69.1%` (`2.73 ms`) | `20.5%` / `95.6%` / `1,359 MB` / **`64.4 MB`** / `55.6M` / `16.9M` / `49.5%` |
| `ed3dgs_fused_v2_m64` | FP16 WMMA | 4.3212 | 2.09× | `3.51e-4 / 4.33e-5` | `70 / 75.8 KB / 0 B / 3` | `4.39 ms` / `24.3%` / `18.0%` / `44.2%` (`1.94 ms`) | `28.1%` / `90.1%` / `658 MB` / `64.8 MB` / `29.4M` / `9.8M` / `25.0%` |
| `ed3dgs_fused_v8_split_m32_fp16_d4` | FP16 WMMA | 5.8315 | 1.55× | `1.89e-4 / 2.49e-5` | `40 / 17.4 KB / 112 B / 8` | — | — |
| **`ed3dgs_fused_v8_split_m64_fp16_d4`**（**split 最优**） | FP16 WMMA | **3.9359** | **2.29×** | **`1.89e-4 / 2.49e-5`** | `80 / 34.8 KB / 112 B / 6` | **`4.01 ms`** (`1.77+1.78+0.47`) / `20.2%` / `18.9%` / `81.1%` (`3.26 ms`) | **`61.0%`** / `81.1%` / **`571 MB`** / `148.9 MB` / `46.6M` / **`0.54M`** / `54.5%` |
| `ed3dgs_fused_v8_split_m64_fp16_d8c` | FP16 WMMA | 4.2941 | 2.10× | `1.89e-4 / 2.49e-5` | `64 / 34.8 KB / 112 B / 4` | `4.33 ms` (`1.93+1.92+0.48`) / `18.7%` / `17.5%` / `74.9%` (`3.24 ms`) | **`74.6%`** / `74.9%` / **`407 MB`** / `149.6 MB` / `46.6M` / **`0.18M`** / `69.4%` |
| `ed3dgs_fused_v8_split_m64_fp32_d8c` | FP32 BB + FP16 H | 5.1608 | 1.75× | **`1.71e-4 / 2.04e-5`** | `64 / 34.8 KB / 112 B / 4` | `5.22 ms` (`2.37+2.36+0.49`) / `36.7%` / `13.9%` / `83.5%` (`4.36 ms`) | `55.4%` / `85.2%` / `883 MB` / `150.8 MB` / `59.1M` / `0.25M` / `68.3%` |
| **`ed3dgs_fused_v8_dual_m64_fp16_d4_c6`**（**Persistent dual 冠军**） | FP16 WMMA (`uint2`) | **3.6426** | **2.48×** | **`1.89e-4 / 2.49e-5`** | **`78 / 34.8 KB / 0 B / 6`** | **`3.79 ms`** / `26.6%` / **`20.0%`** / `77.7%` (`2.94 ms`) | `39.9%` / **`99.4%`** / **`486 MB`** / **`51.7 MB`** / **`24.9M`** / **`0.55M`** / `49.5%` |
| `ed3dgs_fused_v8_dual_m64_fp16_d8c_c4` | FP16 WMMA (`uint2`) | 3.8724 | 2.33× | `1.89e-4 / 2.49e-5` | `64 / 34.8 KB / 0 B / 4` | — | — |
| `ed3dgs_fused_v8_dual_m64_fp16_d8c_c5` | FP16 WMMA (`uint2`) | 3.9913 | 2.26× | `1.89e-4 / 2.49e-5` | `48 / 34.8 KB / 0 B / 5` | — | — |

**E-D3DGS 融合核心归因**：
1. **片外带宽墙被彻底击穿（`-96.4%`）**：`ed3dgs_fused_v2` 将片外 LPDDR5X Miss 流量从 Serial 的 `1,790 MB` 骤降 **`28×`** 至 `64.4 MB`（已逼近读 base/emb + 写 out 的理论下限 `~67 MB`）。
2. **`v2` 最优 `M=32`（`3.91 ms`, `2.31×` vs Serial）**：相比上游 `M=16`（`5.93 ms`），`M=32` 借 `cp.async` 阶段权重 `2×` 复用将 Global Load 与 L2 流量近乎减半（`108M → 55.6M`、`2,473 → 1,359 MB`）且清零 spill，延迟骤降 `-34.1%`；`M=64` 则因 `75.8 KB` SMEM 把并发压至 `3 CTA/SM`（`Occ 25.0%` 仅 `12` warps/SM）而回退至 `4.32 ms`。
3. **精确定量“59 维残差写回税”（`+0.465 ms` / `+84.5 MB`）与 `v8_split` 综合优势**：`v8_split_m64_fp16_d4` 的三核分解为 `1.770 ms (Coarse) + 1.777 ms (Fine) + 0.465 ms (residual_activate，216 GB/s 合并写满)`。尽管比单核 `v2_m32` 多付 `0.465 ms`（`+84.5 MB` 片外 Miss），但凭借 **`31×` 更低 SMEM Bank 冲突**（`0.54M` vs `16.93M`）、**`2.4×` 更低 L2 流量**、**`3×` 更高 L1 命中率**（`61.0%` vs `20.5%`）基本追平总耗时（`3.936` vs `3.911 ms`），且 FP32 WMMA 累加带来约 **`2×` 更高数值精度**；同时单分支 `1.77 ms` 为后续 Colocation 提供了与 Raster（`2.23 ms`）高度均衡的子核。

---

## 4. Model 3：Deformable-3D-Gaussians（Blender `D8/W256`, `Input=93→96`, `Heads=10`）

### 4.1 计算流与评测变体定义
- **Serial 路径（已实测）**：
  - `d3dgs_serial_prefix_fp32`：PyTorch 逐频计算 xyz 10 频 Sin/Cos PE + `timenet(13→256→30)` 并写出 `[N, 96]` FP16；
  - `d3dgs_serial_mlp_{fp32,fp16}`：消费 `[N, 96]` 前 93 维，逐层跑 8 层 `Linear+ReLU`（L4 后 `torch.cat([feat93, h4])` 拼 349 维）+ 合并头 `Linear(256→10)`；
  - `d3dgs_serial_mlp_nocat_fp16`：零填充 `K=93→96` 消除非对齐回退，并用 `F.linear(feat96, W5_x, b5)` + `torch.addmm(..., h4, W5_h.T)` 彻底消除 L5 `torch.cat` 拷贝，测算无框架干扰的纯净逐层 GEMM 下界。
- **Fused 路径（已实测，`csrc/include/deform_d3dgs_device.cuh`）**：
  - `d3dgs_prefix_solo`：帧级 1-block FP32 `timenet` + 逐高斯 `sincosf` 单次约简与 `uint4` 合并写出 `[N, 96]` FP16；
  - `d3dgs_fused_upstream_m{16,32,64}_d{4,8}`：复现 `fengqiyu0317/Deformable-3D-Gaussians`（`MlpScratch` + `WmmaTrunkThreads` + `WmmaHeads`）并扫描 `M ∈ {16, 32, 64} × {4D, 8D}` 定位上游相对最优与根因瓶颈；
  - `d3dgs_fused_v8`（4 组全 8 层 `m{32,64}_d{4,8c}` + 2 组分段 `split_4_4` / `split_2_6`）：紧凑 ping-pong FP16 SMEM（消除 FP32 `hidden` 与常驻 `skip@4` SMEM，体积 `-41.9%`）、64-bit `uint2` 合并加载 + 4-lane shuffle、`N=16` 双列寄存器分块、L1 流式 `skip@4` 与寄存器直出头。

### 4.2 Thor（`sm_110`）Serial 基线实测与 `ncu` 归因
- **测试条件**：同 §3.2（Thor `sm_110`, \(N = 111{,}525\), `seed=42`, `warmup=10, iters=50`）。

| Variant | Precision | Eager (ms) | Graph (ms) | MaxAbs vs FP32 | RMSE vs FP32 | `ncu` Sum / SM% / Ten% / L1% (`L1_eq`) | L2 Hit% / Total / **Off-L2 Miss** (`Eff BW`) |
| --- | :---: | ---: | ---: | ---: | ---: | --- | --- |
| `d3dgs_serial_prefix_fp32` | FP32→FP16 | 4.5696 | 4.8607 | `9.668e-04` | `1.055e-04` | — | — |
| `d3dgs_serial_mlp_fp32` | FP32 | 38.8128 | 38.6453 | `0.000e+00` | `0.000e+00` | — | — |
| `d3dgs_serial_mlp_fp16` | FP16 (FP32 acc) | 12.2334 | 12.2019 | `9.071e-04` | `1.516e-04` | `12.08 ms` / `23.7%` / `11.2%` / `29.2%` (`3.52 ms`) | `27.5%` / `2,583 MB` / **`1,885 MB`** (`156.1 GB/s`) |
| **`d3dgs_serial_mlp_nocat_fp16`** | FP16 (FP32 acc) | 10.0700 | **10.0164** | `9.679e-04` | `1.575e-04` | `9.22 ms` / `15.7%` / `6.29%` / `17.4%` (`1.61 ms`) | `18.5%` / `2,326 MB` / **`1,848 MB`** (**`200.4 GB/s`**) |

**关键瓶颈发现**：
1. **同样被片外 LPDDR5X 带宽硬锁死**：`d3dgs_serial_mlp_nocat_fp16` 合计穿透 L2 **`1.85 GB`**（有效带宽 `200.4 GB/s`），Tensor Core 仅 `6.29%`；其中 **10 个 GEMM 占 `5.29 ms`（`969 MB` miss），8 次独立 ReLU 占 `3.93 ms`（`878 MB` miss, L2 hit `0.1%`）**。即便把 ReLU 全部理想融进 cuBLAS epilogue，单层 GEMM 仍需逐层读写 `[N, 256]` 激活约 `900–970 MB`，物理下界锁死在 **`~4.5–5.3 ms`**；而多层融合可将片外激活流量削减 **`40×–70×`**（降至 `~25 MB` 输入+输出+权重）。
2. **`skip4_cat` 与非对齐维度的隐性惩罚（`-2.19 ms`）**：标准串行中 `skip4_cat` 独占 `1.94 ms`（`122 MB` miss），且 `K=93 / 349` 迫使 `L0`（`0.67 ms`）与 `L5`（`1.81 ms`）回退至 `cutlass_75`；`nocat + pad96` 直接省去 `2.19 ms`。
3. **PyTorch 串行 Prefix 开销显著**：20 个独立 `sin/cos` + `cat` 耗时 `4.57 ms`，验证了 Step 3 定制融合 Prefix 内核的高收益。

### 4.3 Thor（`sm_110`）Fused 路径实测与 `ncu` 归因
- **测试条件**：同 §3.2（Thor `sm_110`, \(N = 111{,}525\), `seed=42`, `warmup=10, iters=50`, 未锁频）；全部 13 组变体通过 `ptxas -v`（**`0 B` stack / `0` spill**、严格 **`barriers == 3`**）与 FP32 参考校验（全部 MLP 融合变体均达一致的 `MaxAbs = 8.401e-04 / RMSE = 1.462e-04`，无 NaN/Inf）；产物见 `.cache/multi_model_eval/step2_3_fused.json`、`step3_v8_all.json`、`ncu_step2_3/`、`ncu_step3_v8/`。

| Variant | K | Graph (ms) | vs Upstream (`17.36`) | vs Serial `nocat` (`10.02`) | Regs / SMEM / CTA | `ncu` Dur / SM% / Ten% / L1% (`L1_eq`) | L1Hit% / L2Hit% / L2 MB / **Off-L2 Miss** / **GLd** / **SWf** / Occ% |
| --- | -: | ---: | ---: | ---: | :---: | --- | --- |
| **`d3dgs_prefix_solo`** | 2 | **0.1545** | — | **29.6×**（vs PyTorch `4.57`） | `28 / 6.6 KB / 6` | `0.19 ms` (`0.045+0.149`) / `55.8%` / `0%` / `26.2%` (`0.05 ms`) | `21.6%` / `8.4%` / `22 MB` / **`21.9 MB`** / `0.07M` / — / `77.6%` |
| `d3dgs_fused_upstream_m16_d4` | 1 | 17.3747 | 1.00× | 0.58× | `48 / 29.1 KB / 7` | — | — |
| **`d3dgs_fused_upstream_m16_d8`**（**上游最优**） | 1 | **17.3617** | 1.00× | 0.58× | `40 / 29.1 KB / 6` | `17.38 ms` / `18.4%` / `11.6%` / **`99.6%`** (`17.32 ms`) | `50.2%` / `99.6%` / `6,838 MB` / **`24.9 MB`** / **`448.7M`** / — / `99.7%` |
| `d3dgs_fused_upstream_m32_d4` | 1 | 18.2662 | 0.95× | 0.55× | `56 / 58.1 KB / 3` | — | — |
| `d3dgs_fused_upstream_m32_d8`（上游默认） | 1 | 18.1654 | 0.96× | 0.55× | `48 / 58.1 KB / 3` | `18.47 ms` / `16.6%` / `10.9%` / `91.3%` (`16.86 ms`) | `82.9%` / `95.9%` / `2,361 MB` / `25.2 MB` / **`447.8M`** / — / `50.0%` |
| `d3dgs_fused_upstream_m64_d4` | 1 | 25.1864 | 0.69× | 0.40× | `56 / 116.2 KB / 1` | — | — |
| `d3dgs_fused_upstream_m64_d8` | 1 | 22.4462 | 0.77× | 0.45× | `48 / 116.2 KB / 1` | `22.77 ms` / `13.2%` / `8.8%` / `74.4%` (`16.93 ms`) | `73.0%` / `99.3%` / `3,679 MB` / `26.2 MB` / **`447.4M`** / — / `16.7%` |
| `d3dgs_fused_v8_m32_d4` | 1 | 9.8681 | 1.76× | 1.02× | `48 / 33.8 KB / 6` | `10.05 ms` / `34.2%` / `20.0%` / `85.7%` (`8.61 ms`) | `14.4%` / `99.6%` / `3,330 MB` / `25.4 MB` / `127.4M` / `53.6M` / `49.6%` |
| `d3dgs_fused_v8_m64_d4` | 1 | 8.5374 | 2.03× | 1.17× | `64 / 67.6 KB / 3` | `8.77 ms` / `24.7%` / `23.0%` / `64.2%` (`5.63 ms`) | `68.4%` / `99%+` / `691 MB` / `25.0 MB` / `71.2M` / `53.6M` / `25.0%` |
| `d3dgs_fused_v8_m32_d8c` | 1 | 8.8724 | 1.96× | 1.13× | `48 / 33.8 KB / 5` | `8.93 ms` / `38.6%` / `22.5%` / `96.2%` (`8.59 ms`) | `12.2%` / `99.3%` / `3,415 MB` / `25.1 MB` / `127.4M` / `53.6M` / `82.8%` |
| **`d3dgs_fused_v8_m64_d8c`**（**全 8 层最优**） | 1 | **6.1280** | **2.83×** | **1.63×** | `64 / 67.6 KB / 3` | **`6.23 ms`** / `34.7%` / **`32.3%`** / `91.0%` (`5.67 ms`) | `17.6%` / `98.6%` / `1,799 MB` / **`25.1 MB`** / **`71.2M`** / **`53.6M`** / `49.6%` |
| `d3dgs_fused_v8_split_4_4` (`<0,4>+<4,8>`) | 2 | **6.4593** | 2.69× | 1.55× | `64 / 67.6 KB / 3` | `6.53 ms` (`2.552+3.983`) / `33.6%` / `30.8%` / `87.9%` (`5.75 ms`: `2.31+3.44`) | `18.3%` / `92.2%` / `1,848 MB` / `154.4 MB` (`75.7+78.7`) / `73.0M` / `54.2M` / `49.5%` |
| `d3dgs_fused_v8_split_2_6` (`<0,2>+<2,8>`) | 2 | **6.4552** | 2.69× | 1.55× | `64 / 67.6 KB / 3` | `6.52 ms` (`1.108+5.407`) / `33.4%` / `30.9%` / `88.2%` (`5.75 ms`: `0.97+4.78`) | `18.7%` / `91.7%` / `1,861 MB` / `154.4 MB` (`75.2+79.3`) / `73.0M` / `54.2M` / `49.5%` |

**Deformable-3D-Gaussians 融合核心归因**：
1. **`d3dgs_prefix_solo` 逼近带宽屋顶（`29.6×` 加速）**：从 PyTorch 串行 `4.57 ms` 压至 **`0.1545 ms`**（`pe_pack` `0.1488 ms`, `SM 72.5%`, `Occ 95.9%`, `Off-L2 Miss 21.8 MB` 逼近理论读写下限 `22.7 MB`），前缀不再构成瓶颈。
2. **上游 `d3dgs_fused_upstream` 全面慢于 Serial 的双根因**：虽然融合将片外 Miss 从 `1,848 MB` 狂降 **`74×`** 至 `24.9 MB`，但上游将 `for (row = 0; row < M; row += 16)` 写在 `k` 循环外侧，**完全缺乏跨行寄存器级权重复用**——因此无论 `M=16/32/64`，Global Load 纹丝不动锁在 **`448M` sectors（`14.3 GB` L1 权重流量）**，把 L1/TEX 钉死在 `99.6%`（`L1_eq = 17.3 ms`）；同时大 `MlpScratch`（`29 → 58 → 116 KB`）随 `M` 增大把 Occupancy 压垮至 `16.7%`，导致越大 `M` 反而越慢（`17.36 → 18.17 → 22.45 ms`）。
3. **`d3dgs_fused_v8` 三级优化击穿 L1/TEX 墙（`17.36 → 9.09 → 6.13 ms`）**：
   - **紧凑 SMEM + `M=64` 4× 寄存器权重复用**（初版 `N=8`, 32-bit B）：`17.36 → 9.09 ms`（`GLd 448.7M → 158.7M`, `SMEM -41.9%` 使 `M=64` 并发升至 `3 CTA/SM`）；
   - **64-bit `uint2` 合并加载 + 4-lane shuffle + `N=16` 双列分块**：消除 32-bit 半扇区 2× 过取并将 `ldmatrix` SMEM wavefront 减半（`GLd 158.7M → 71.2M` `-84.1% vs 上游`、`SWf 106.3M → 53.6M` `-49.6%`），延迟再降 `-32.6%` 至 **`6.1280 ms`**（Tensor 利用率升至 `32.3%`，较上游提速 **`2.83×`**，较 Serial `nocat` 提速 **`1.63×`**）；
   - **`8D kColSplit` 决定性增益**：`m64_d4` 与 `m64_d8c` 的 `GLd` / `SWf` / `L1_eq` 完全相同，但 `8D kColSplit` 零额外 SMEM 将活跃 warp 从 `12w → 24w`（`Occ 25.0% → 49.6%`），将延迟从 `8.54 ms` 再压降 `-28.2%` 至 `6.13 ms`。
4. **两段切层（`4+4` / `2+6`）仅增 `+0.33 ms`（`+5.3%`）带宽税**：切段写出并读回 `[111525, 256]` FP16 增加 `+129.3 MB` 片外流量（`25.1 → 154.4 MB`），因与计算部分重叠仅增 `0.33 ms`；`split_4_4` 的 Seg 1 为 `2.552 ms`（`L1_eq 2.31 ms`）、`split_2_6` 的 Seg 1 为 `1.108 ms`（`L1_eq 0.97 ms`），但单核 SMEM（`67.6 KB`）与寄存器（`64`）并未因切层缩小。

---

## 5. 三模型 Deform Serial vs Fused 横向总表（Thor `sm_110`, \(N = 111{,}525\)）

| 模型 | 单高斯 MACs | 最优 Serial FP16 (Graph) | 上游 Fused 基线 | 最优 v8 Fused (Graph) | v8 vs Serial | v8 vs 上游 Fused | 片外 Miss (Serial → v8) | v8 `L1_eq` / Tensor% | v8 静态资源 (`Regs / SMEM / Loc / Bar`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **4DGaussians** (`W=128`, 5H) | `93.6k` (`1.0×`) | — | `4.900 ms` (`v7 M=16`) | **`1.731 ms`** (`8D d8c`) / `1.932 ms` (`4D`) | — | **2.83×** | `— → ~24 MB` | `1.55 ms` / `19.6%` (`4D`) | `64 / 34.9 KB / 0 B / 3` |
| **E-D3DGS** (`W=128`, 双分支 5H) | `187.1k` (`2.0×`) | `9.024 ms` (`prefix`) | `5.934 ms` (`v2 M=16`) | **`3.643 ms`** (`v8_dual_d4_c6`) / `3.911 ms` (`v2 M=32`) | **2.48×** | **1.63×** | `1,790 → 51.7 MB` (`-97.1%`) | `2.94 ms` / `20.0%` (`v8_dual`) | `78 / 34.8 KB / 0 B / 3` (`v8_dual`) |
| **Deformable-3D-Gaussians** (`D8/W256`) | `508.9k` (`5.4×`) | `10.016 ms` (`nocat`) + `4.57 ms` PE | `17.362 ms` (`m16_d8`) / `18.165 ms` (`m32_d8`) | **`5.884 ms`** (Persistent `m64_d8c`) / `6.128 ms` (Static) + **`0.155 ms`** PE | **1.70×** (MLP) / **2.42×** (含 PE) | **2.95×** (MLP) | `1,848 → 25.1 MB` (`-98.6%`) | `5.67 ms` / `32.3%` (`m64_d8c`) | `80 (64) / 67.6 KB / 0 B / 3` (`m64_d8c`) |

---

## 6. 跨模型与跨设备（Orin `sm_87`）共性要点

1. **为什么不能跳过多层融合直接做“单层 GEMM + Raster”**：在 \(N = 111{,}525\) 下，E-D3DGS 与 Deformable-3D-Gaussians 的 Serial 路径均因层间激活超过 32 MB L2 而顶死 ~200 GB/s 片外带宽墙，即便理想融合 ReLU epilogue 仍有 `~900–970 MB` 片外税；多层片上融合是打破该带宽墙的必要前提。
2. **Orin（`sm_87`, `4 MB` L2, `192 KB` L1+SMEM）下的重点风险（待实测验证）**：
   - **权重与写回压力放大**：`E-D3DGS` 59 维输出写回（`~26 MB`）与 `Deformable-3D-Gaussians` `1–2 MB` 权重极易冲刷 Orin `4 MB` L2，必须使用 **FP16 权重存储**，并对宽输出写回评估 **`__stcs` 流式非临时存储**；
   - **切段融合拐点更严苛**：单层 `[N, 256]` FP16（`54.5 MB`）远超 `4 MB` L2，在 Orin 上分段写回中间激活几乎必然直打 LPDDR5，只有极小 \(N\)（如 \(N \le 8\text{k}\)）才能驻留 L2，因此在 Orin 上更偏向全层紧凑融合 + 横向切高斯。
