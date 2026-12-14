# v8 融合 Kernel 设计准则、硬件资源权衡与跨负载/跨架构演进分析

- **记录日期**：2026-11-29（已整合 Phase 4 `4R+4D` 补测与协同 `8D` 实测数据，Asia/Hong_Kong）
- **文档定位**：对 Phase 3（v8 重新 Fuse、联合资源调优、里程碑 `ncu` 及 P0 探索）与 Phase 4（FP32 无损 `4R+4D` 高 `CTA/SM` 补测、协同 `8R+8D` / `4R+8D` 与 `ncu` 归因）进行方法论与架构级复盘，沉淀三类长期可复用结论：
  1. Solo Kernel 直接 Fuse 的净收益边界与生效前提；
  2. 不同配置背后的硬件资源约束优先级与 Tradeoff 权衡方法；
  3. 面对更大高斯规模、更复杂 Deform 计算流及迁移至不同硬件（如 Jetson Orin `sm_87`）时，哪些结论继续成立、算子需要做哪些演进。
- **关联实测报告**：
  - [Phase 3 & 4 综合实验与 NCU 剖析报告](fused-v8-results.md)（Thor 实测全量 57 组融合数据与 15 组 `ncu` 计数器）
  - [Phase 4：FP32 无损 `4R+4D` 补测与协同 `8R+8D` / `4R+8D` 专题报告](fused-v8-fp32-4r4d-and-d8-results.md)
  - [Thor 融合 Kernel 性能瓶颈定量归因报告](thor-fused-bottleneck-attribution.md)（基线 `tensor_v7_ca_wide`：`6.833 ms`）
  - [Phase 1：Deform Solo 实验结果](deform-v8-solo-results.md) / [Phase 2：Raster Solo 实验结果](raster-v8-solo-results.md)
- **数据边界声明**：本文第 1–2 节的量化结论均基于 NVIDIA Thor（`sm_110`，20 SMs，CUDA `13.0`，未锁频，`flame_steak_cam00_5f.pt` 5 帧，\(N=111{,}525\)，`1352×1014`，`warmup=10, iters=50`）实测；第 3 节中 `sm_87`（Orin）硬件规格经 CUDA 13.0 `/usr/local/cuda-13.0/include/cuda_occupancy.h` 核验，跨规模/跨硬件性能预测为基于架构约束的工程推演，落地时须在目标环境复测确认。

---

## 1. Solo Kernel 直接 Fuse 的净收益拆解与生效前提

### 1.1 `v7 → v8 Solo → v8 Re-Fused` 三段收益定量拆解（Thor 5 帧中位数）

| 对比组 | `solo_R` | `solo_D` | Solo 串行之和 | 融合耗时 (`mode=2`) | **纯 Fuse 净收益（vs 同版 Solo 和）** | 较 `v7_wide` (`6.833 ms`) 总提速 | 距理论下界 \(\max(R, D)\) 倍数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原默认基线 `tensor_v7_ca` | `3.909 ms` | `4.899 ms` | `8.808 ms` | `8.301 ms` | `1.061×` (`-0.507 ms`) | `0.823×` | `1.69×` |
| 原最优基线 `tensor_v7_ca_wide` | `3.077 ms` | `4.900 ms` | `7.977 ms` | `6.833 ms` | `1.167×` (`-1.144 ms`) | `1.000×` | `1.39×` |
| **v8 FP16 总冠军 `pers_r8_b64_m64_fp16_c4`** | **`2.226 ms`** | **`1.932 ms`** | **`4.159 ms`** | **`3.448 ms`** | **`1.206×` (`-0.711 ms`, `-17.1%`)** | **`1.982×` (`-49.5%`)** | `1.55×` |
| **v8 FP32 无损冠军 `pers_r8_b32_m64_fp32_c4`** | **`2.270 ms`** | **`2.437 ms`** | **`4.708 ms`** | **`3.954 ms`** | **`1.190×` (`-0.754 ms`, `-16.0%`)** | **`1.728×` (`-42.1%`)** | `1.62×` |
| v8 `4R+4D` 冠军 `static_r4_b32_m32_fp16_c5` | `2.572 ms` | `2.607 ms` | `5.180 ms` | `3.978 ms` | **`1.302×` (`-1.202 ms`, `-23.2%`)** | `1.718×` (`-41.8%`) | `1.53×` |
| v8 `4R+4D` FP32 无损冠军 `pers_r4_b32_m64_fp32_c6` | `2.573 ms` | `2.437 ms` | `5.010 ms` | **`4.173 ms`** | `1.201×` (`-0.838 ms`, `-16.7%`) | `1.638×` (`-38.9%`) | `1.62×` |
| v8 协同 `8R+8D` (`kColSplit`) `pers_r8_d8c_b64_m64_fp32_c3` | `2.227 ms` | **`2.311 ms`** | `4.538 ms` | `4.444 ms` | `1.021×` (`-0.094 ms`, `-2.1%`) | `1.538×` (`-35.0%`) | `1.92×` |
| v8 `M=32` 满占用 `pers_r8_b32_m32_fp16` | `2.271 ms` | `2.611 ms` | `4.882 ms` | `3.989 ms` | `1.224×` (`-0.893 ms`, `-18.3%`) | `1.713×` (`-41.6%`) | `1.53×` |
| *反例：静态错配 `static_r8_b64_m64_fp16_c3`* | `2.226 ms` | `1.931 ms` | `4.157 ms` | `4.572 ms` | **`0.909×` (`+0.415 ms` 负收益！)** | `1.494×` | `2.05×` |

### 1.2 Solo 直接 Fuse 带来的三类真实收益与生效前提

1. **总提速（`6.833 → 3.448 ms`, `-3.385 ms`）的两段构成**：
   - **Solo 算法重构（Phase 1 & 2）**：把串行之和从 `7.977 ms` 压到 `4.159 ms`（`-3.818 ms`，`-47.9%`），核心是解除 Deform L1/TEX 死锁（`144.5M → 21.8M` Global Load Sectors）与 Raster SMEM 读压力（`-42% ~ -68%`）；
   - **直接 Fuse（Phase 3）**：在已经高度压缩的 v8 solo 之上，再稳定兑现 **`1.19×–1.30×`（`-0.71 ~ -1.20 ms`）** 的纯融合净加速，实现真正的异构管线重叠（Tensor Core 与 Raster FMA/XU 同 SM 并发）。
2. **Persistent 双游标融合附带的隐性缓存红利**：
   - 相对 Static 融合，Persistent 常驻 CTA 持续消费相邻 Deform tile，使 ~160 KB 权重热驻 L1，**L1 Hit Rate 抬升 `+15.4 ~ +19.2 pp`**（`54.6% → 70.0%` / `59.5% → 78.5%`），**L2 总流量再降 `-28% ~ -42%`**。
3. **直接 Fuse 并非自动赚钱——必须满足两个硬前置条件**：
   - **前提 A（共享瓶颈留出余量）**：若单算子本身已打满共享数据通路（如原 v7 Deform 独占 `98.5%` L1/TEX），直接 fuse 只会正面碰撞（`tensor_v7_ca` 仅 `1.061×`）；
   - **前提 B（调度与 tile 比例解耦）**：在 `M=64` 下 `deform_tiles=1,743` 仅为 `raster_tiles=5,440` 的 `32%`，直接用 Static 1:1 配对融合会出现 **`0.909×` 负收益**（重叠率仅 `26.6%`）；改用 Persistent 双独立 `atomicAdd` 游标后立刻反转为 **`1.206×` 正收益**（重叠率 `84.6%`）。
4. **为什么融合后无法打到零争用下界 \(\max(\text{solo\_R}, \text{solo\_D}) = 2.226\text{ ms}\)（剩余 `1.222 ms` 缺口拆解）**：
   - **SM Warp 池拆分惩罚（主因，约 `~0.5–0.6 ms`）**：solo `r8_b64` 独占 `48` Raster warps/SM，solo `m64` 独占 `20` Deform warps/SM；融合 `48w` 拆成 `32R + 16D` 后，每侧独立可用 warp 减少，壳内 `mode=0/1` 耗时本身就高于 solo；
   - **残余共享通路争用（约 `~0.4–0.5 ms`）**：融合后 `L1/TEX` 升至 `75.9%`（`solo_r=42%`, `solo_d=80%`）、LSU/SMEM 管线与 `2.38M` Local Spill 共同推高 `short_scoreboard (3.91)` 与 `barrier (3.74)`；
   - **工作量非对称尾段空转（约 `~0.2 ms`）**：`pers_r8_b64_m64_fp16_c4` 仍有 `15.4%` 非重叠时间（因 `solo_R = 2.23 ms > solo_D = 1.93 ms`）。

---

## 2. 硬件资源约束、优先级排序与 Tradeoff 权衡方法

### 2.1 Thor（`sm_110`）实测硬件资源硬边界（`cudaGetDeviceProperties` + `cuda_occupancy.h`）

| 硬件维度 | Thor（`sm_110`）实测规格 | 关键分配粒度与隐性悬崖 |
| --- | --- | --- |
| SM / SMSP / Warps | `20 SMs`，`4 SMSP/SM`，上限 **`48 warps/SM`**（`1,536 threads`） | `24 CTAs/SM` 上限；每 SMSP 最多 `12 warps` |
| 寄存器文件 | `65,536 regs/SM`（`16,384 regs/SMSP`），单线程上限 `255` | 按 Warp 以 **`256 regs`（`8 regs/thr`）** 向上取整：`48w → 40 regs`、`40w → 48 regs`、`36w → 56 regs`、`32w → 64 regs`、`24w → 80 regs` |
| 统一 L1 + SMEM | **`256 KB/SM`**（SMEM 最大 `228 KB`，静态单 CTA 上限 `48 KB`） | 每 CTA 隐性扣 **`1,024 B` 保留 SMEM**，按 `128 B` 取整；离散档位 `0/8/16/32/64/100/132/164/196/228 KB`，剩余 L1 = `256 KB - SMEM_bucket` |
| 硬件 Named Barriers | **`24 barriers/SM`**（单 CTA ID `0..15`） | \(\text{CTA/SM}_{\text{bar}} = \lfloor 24 / B_{\text{CTA}} \rfloor\)；v8 `B=3` 容 `8 CTAs/SM`（零制约），原 v7 `d8` `B=16` 锁死 `1 CTA/SM` |
| L2 Cache | **`32.00 MB`**（支持 `24 MB` persisting L2） | 足以完整装下 `111k` 场景 Raster 全部属性工作集（L2 命中 `88%–95%`） |

### 2.2 实验钉死的 4 级硬件约束优先级（附正反实测证据）

57 组配置 + 15 组完整 `ncu` 清晰揭示了不同约束对端到端延迟的影响权重，严格呈现 **4 级层次结构**：

$$\textbf{P1 算法级寄存器权重复用（访存总量）} \;>\; \textbf{P2 Occupancy 与调度解耦（可调度 Warp 数）} \;>\; \textbf{P3 轻度 Spill 与 L1 Carveout} \;>\; \textbf{P4 异构 Warp 配比（R:D 比例）}$$

1. **优先级 1（硬底线）：算法级寄存器权重复用（Global Load Sectors / L1 流量上限）**
   - **证据**：在 P0 消融中，`m64_h32_c4` 与 `m64_h64_c4` 同样是 `48w` 满占用，且 `h32_c4` 拥有更大 L1（`124 KB` vs `92 KB`）和近乎归零的 Local Spill（`58K` vs `2.38M`），却因寄存器权重复用从 `4×` 降至 `2×` 导致 Global Load Sectors 暴涨 `+70.2%`（`30.4M → 51.8M`），最终反而慢 **`+0.525 ms`**（`3.973` vs `3.448 ms`）；`h16_c4`（`1×` 复用，`156 KB` L1，`0 B` spill）进一步退化至 `5.730 ms`。
   - **Phase 4 协同 `8D` 进一步实锤**：在完全相同的 `8R+8D b64 M=64 FP32 @ c3`（`24R+24D, 124 KB L1`）包络下，行切分 `kRowSplit` 虽将 `Local Sectors` 从 `8.20M` 彻底清零至 `0/0`、拿到全场最低 L2 流量（`539.4 MB`）与 `76.57%` L1 命中率，却因 Head1/Tail 寄存器级权重复用从 `4× → 2×` 导致 `Global Load Sectors` 暴涨 `+55.7%`（`36.68M → 57.10M`）、`L1/TEX` 冲至 `81.97%`，最终反慢于列切分 `kColSplit` **`+0.270 ms`**（`4.714` vs `4.444 ms`）。
   - **规律**：**即便是同 CTA 内并发的 L1 热命中，也无法替代寄存器级权重复用**（因为瓶颈在于 L1/TEX 指令发射吞吐而非 L2 容量）。绝不能为了省 SMEM 或降 Spill 去破坏 `M=64, H=64` 的 `4×` 寄存器复用。
2. **优先级 2（核心乘数）：Occupancy（`>= 36–48 warps/SM`）与调度解耦（Static vs Persistent）**
   - **Occupancy 红线证据**：异构融合把 SM 的 warp 池切分给两套独立算子，且核内同时存在高密度 `barrier`、`XU (expf)`、`SMEM` 与 `long_scoreboard` 停顿，必须靠高 TLP 隐藏延迟：
     - `<= 24 warps/SM` 全部崩塌（`r4_m64_c2` 虽 `107 regs / 0 spill / 156 KB L1` 却慢至 `7.420 ms`；`r8_m64_c2` 慢至 `4.997 ms`）；
     - `36w → 48w` 持续大幅盈利：`pers_r8_b64_m64_fp16` 从 `c3 (36w, 0 spill)` 推至 `c4 (48w, 68/56B spill)`，实测 `Eligible/SMSP` 暴涨 **`+47.9%`（`1.19 → 1.76`）**、IPC 从 `2.35 → 2.69`，耗时直降 **`-0.384 ms`**（`3.833 → 3.448 ms`）；`FP32` 无损同样从 `4.199 → 3.954 ms`；Phase 4 中 `4R+4D M=64 FP32` 亦呈严格单调收益：`c4 (32w) 4.794 ms → c5 (40w) 4.307 ms (-0.487 ms) → c6 (48w) 4.173 ms (-0.135 ms)`。
   - **调度解耦证据**：`Static` 仅在「短 CTA + 单侧 warp 偏少」时借 Thor `sm_110` 硬件退役期提前补位占优（如 `static_r4_c5` `3.978 ms` vs `pers_r4_c5` `4.247 ms`）；一旦 `deform_tiles` 与 `raster_tiles` 比例悬殊（`M=64` 的 `1:3.12`）或需要保权重 L1 热驻留，**Persistent 双独立 `atomicAdd` 游标（`P = SM数 × active_ctas`）呈压倒性优势（`-0.740 ms`）**。
3. **优先级 3（软约束，有明确容忍阈值）：轻度 Register Spill 与 SMEM Carveout / 剩余 L1**
   - **证据**：只要 `Local Sectors` 占比保持低位且 `L1/TEX` 未重新打满（`< ~85%`），`24 B` 栈帧（每 SM `36 KB`）可完全吸收在 `92 KB` L1 内（`FP16 c4` 仅 `2.38M` Local Sectors、`L1/TEX = 75.9%`），用轻微 spill 换 `48w` 满占用大赚 `-0.384 ms`。
   - **边际收敛边界与 Thor `28 KB` L1 下界**：在 `FP32 c4` 中 Local Sectors 涨至 `8.20M`、`L1/TEX` 涨至 `79.3%`，升 `c4` 收益收窄至 `-0.182 ~ -0.245 ms` 且 `b32`（`3.954 ms`）反超 `b64`（`4.017 ms`）。Phase 4 进一步探明 Thor（`32 MB` L2）的 L1 挤压底线：`4R+4D M=64 c6` 将剩 L1 压至仅 `28 KB`（L2 流量由 `c5` 的 `611.5 MB` 升至 `667.6 MB`，L2 命中率 `91.9%` 兜底），但凭 `90.4% Occ / 2.83 IPC` 仍较 `c5 (60 KB L1, 0.09M Local)` 净胜 `-0.135 ms`；此外协同 `8D` `kColSplit`（`d8c`）将实测 Local Sectors 大砍 **`-69.4%`**（`8.20M → 2.51M`，spill 位于热 `k` 循环之外）。
4. **优先级 4（精细匹配）：异构 Warp 配比（`8R+4D` vs `4R+4D`）与 Raster `BatchSize`（`32` vs `64`）**
   - **Warp 配比与双侧并发 Tile 均衡（Phase 4 实锤）**：在 `flame_steak`（\(N=111\text{k}\)）下，`8R+4D c4`（`32R+16D`）壳内双侧高度齐平（`R(m0)=2.817 ms`, `D(m1)=3.014 ms`，重叠 `95.4%`）；Phase 4 实测将 SM warp 池向 Deform 倾斜至 `8R+8D c3`（`24R+24D`）或 `4R+8D c4`（`16R+32D`）后，虽把 `D(m1)` 压低至 `2.747 / 2.432 ms`，却因 Raster 并发 tile 数降至 3–4 个、warp 缩水导致 `R(m0)` 恶化至 `3.276 / 3.974 ms`，引发 `27%–46%` 尾段空转（端到端 `4.444 / 5.095 ms`）。同为 `24R+24D` 时，`4R+4D c6`（`4.173 ms`, 6 并发 tile, `IPC 2.83`）凭更低 SMEM 读与 `barrier` 以 `-0.271 ms` 战胜 `8R+8D d8c c3`（`4.444 ms`, 3 并发 tile, `IPC 2.45`）。反之，在 Deform 更重的 `M=32 FP32` 下 `4R+4D c5/c6`（`4.480–4.490 ms`）反超 `8R+4D c4`（`4.711 ms`）。
   - **Raster `BatchSize`**：在 `r8` 下 `b64` 仅多占 `1.28 KB` SMEM 即可将 `barrier` stall 压低 `-23% ~ -27%`（`FP16 c4` 中 `barrier 4.84 → 3.74`，净快 `-0.125 ms`）；仅当 `L1/TEX` 逼近高位且 Spill 偏重时（如 `FP32 c4`），`b32` 才以更低 SMEM/L1 压力略胜。

### 2.3 本项目沉淀的 5 步 Tradeoff 权衡方法论

1. **先画精确硬件包络表**：基于目标 GPU 的 `cudaOccMaxActiveBlocksPerMultiprocessor` 画出各 `(Threads, CTA/SM)` 的 `(Regs, SMEM_bucket, 剩 L1, Barriers)` 悬崖表，避开盲目试错（如直接发现 `4R+4D c5` 落在 `96.9 KB <= 100 KB` 甜点）。
2. **先锁算法级最小访存再谈融合**：用 solo 核 + `ncu` 把 Global Load Sectors 与 SMEM Bank Conflicts 打到底（如 `M=64` 与无冲突 `half2` 写回），且全程遵守 Fusion-Ready 契约（独立 `Scratch`、静态命名 barrier、单 tile 接口）。
3. **用 `__launch_bounds__` 主动扫描 `Occupancy × Spill` 拐点**：不要迷信 `0 B spill`；重点对比 `c3` 与 `c4`（或 `c5/c6`），看 `Eligible/SMSP` 增益是否压过 `Local Sectors` 与 L1 缩减代价。
4. **用片上 `clock64()` 重叠率与 `mode=0/1` 隔离选调度模式**：出现 tile 比例失衡或权重跨 CTA 冷启动时切换 Persistent 双独立游标，并保持默认 `P = SM数 × active_ctas`。
5. **用 `ncu` 闭环验证剩余瓶颈**：盯死 5 个核心指标——`L1/TEX %`、`Global/Local Sectors`、`SMEM Wavefronts & Bank Conflicts`、`Eligible/SMSP`、Top-5 Stalls，决定下一跳是否值得投入。

---

## 3. 跨规模、跨模型复杂度与跨硬件（如 Orin）的泛化与演进分析

> 本节明确区分：**[继续适用]** 表示可直接沿用的 Phase 3 结论与机制；**[需要演进]** 表示随条件变化将触及瓶颈、需调整算子设计或配置的部分。

### 3.1 场景一：高斯点规模大幅增加（如 \(N: 111\text{k} \to 500\text{k}\text{–}2\text{M}\)，分辨率不变）

- **工作量变化特征**：Deform MLP 计算量严格线性 \(\propto N\)（`deform_tiles` 涨至 `7.8k–31k`），而 Raster 受前到后像素早退（\(T \le 10^{-4}\)）保护呈次线性增长（\(\propto N^{0.3 \sim 0.6}\)）；**计算天平将彻底反转回 Deform 重主导（`solo_D >> solo_R`）**，且 `deform_tiles` 远超 `raster_tiles`（`1.5×–6×`）。
- **[继续适用]**：
  - `M=64, H=64` 寄存器级 `4×` 权重复用、无冲突 `half2` SMEM 布局、静态命名 barrier（`<= 3`）完全适用；
  - Persistent 双独立 `atomicAdd` 游标天然适应 `deform_tiles >> raster_tiles` 任意比例，且连续消费更多 Deform tile 让 L1 权重热驻留收益更高；
  - `>= 40–48 warps/SM` 满占用优先于强求零 spill 的原则不变。
- **[需要演进]**：
  1. **Warp 配比须向 Deform 倾斜（解决 `D-only` 长尾；Phase 4 已完成算子实现与验证）**：当前 `8R+4D`（`33%` Deform）会造成 Raster 过早结束、后半程 `67%` warp 闲置。Phase 4 已落地并验证 **CTA 内 8-warp 协同共享 1 份 `DeformScratchV8<64>`（`bar = 3`）的 `4R+8D`（`67%` Deform）与 `8R+8D`（`50%` Deform）**：必须选用列切分 **`kColSplit`（`d8c`）**（严禁牺牲 `4×` 权重复用的 `kRowSplit`），实测可将 Solo Deform 刷新至 `2.311 ms`（FP32）/ `1.731 ms`（FP16）、将壳内 `D(m1)` 压低 `-19.3% / -8.9%`（`3.014 → 2.432 / 2.747 ms`）并削减 Local Sectors `-69.4%`。
  2. **动态 Warp 角色重分配（Dynamic Warp Re-specialization / Work Stealing）**：在 Persistent 外壳下，当 `raster_cursor >= raster_tiles` 后，空闲的 Raster warps 不必直接退出，可切换为第二组 Deform worker 继续消费 `deform_cursor`（只需额外 1 个静态 barrier ID，`bar <= 4`），彻底消除 `D-only` 尾段空转。
  3. **大 `N` 下的 L2 写回污染防护**：当 \(N \ge 500\text{k}\) 时，Deform 输出 `[N, 59] FP32` 达 `118–470 MB`（远超 `32 MB` L2），建议对 Deform 写回启用非临时/流式存储（`__stcs` / `st.global.cs`），避免把 Raster 复用的高斯属性从 L2 挤出。

### 3.2 场景二：Deform 计算流更复杂（如 MLP 更深 `6–8` 层、更宽 `128 → 256`，或引入 HexPlane / 哈希编码）

- **工作量变化特征**：
  - **更深 MLP（如 6–8 层 × 128 宽）**：权重总量从 `~160 KB` 涨至 `0.4–1.0 MB`（不再能全量热驻 `92–156 KB` L1），且 `solo_D >> solo_R`；
  - **更宽 MLP（128 → 256）**：单份 `activated[64 × 264]` 即达 `33.8 KB`，`activated + hidden` 达 `67.6 KB` 直接突破 `48 KB` 静态 SMEM 上限；
  - **特征编码前置（HexPlane / HashGrid 查表）**：引入高随机性的全局访存与插值，重新拉高 `long_scoreboard` 与 L1 miss。
- **[继续适用]**：
  - Activation-Stationary（保持大行块 \(M=64\) 在片上完成多层计算、不把中间激活写回全局内存）价值会**成倍放大**；
  - Fusion-Ready 独立 `Scratch` + 显式命名 barrier 契约 + Persistent 双游标依然是最稳固的融合外壳。
- **[需要演进]**：
  1. **MLP 更深导致权重超出 L1（`> 128 KB`）→ 启用「跨 CTA 同层同步 / 权重局部性调度（方案 4 / 更大批复用）」**：当前 Persistent 中 80 个 CTA 异步跑在不同 head/层上，权重 `160 KB` 勉强能共同热驻 L1/L2；若权重膨胀至 `> 512 KB`，异步错层会导致权重在 L1 互相驱逐，需考虑**在单个 CTA 内连续对同一层跑多批 tile（或方案 4 的 L2 chunk 缓冲）** 以提高 L1 权重时间局部性。
  2. **MLP 更宽（`256`）→ SMEM 切块 + 8-warp 协同**：取消整行驻留两份全宽 buffer，改为 **K/N 维度分块计算** 或 **8-warp 协同共享 `DeformScratch` + Opt-in 动态 SMEM**，同时把 `d_tid` 从 `128` 扩展到 `256`（`4R+8D` / `8R+8D`）。
  3. **含哈希/平面查表 → 异步拷贝与 L1 容量回归高优先级**：随机查表会让 `long_scoreboard` 重新成为主 stall，此时应引入 `cp.async` 流水线预取特征，并把 L1 预算守在 `>= 124 KB`（不能再像纯 dense MLP 那样压到 `92 KB` 或 `28 KB`）。

### 3.3 场景三：迁移至不同硬件（以 NVIDIA Jetson AGX Orin `sm_87` 为例）

下表对比 Thor（`sm_110`）与 Jetson AGX Orin（`sm_87`，Ampere 架构）经 `cuda_occupancy.h` 核验的精确硬件差异：

| 硬件参数 | NVIDIA Thor（`sm_110`） | NVIDIA Jetson AGX Orin（`sm_87`） | 对当前 v8 融合核的直接影响 |
| --- | :---: | :---: | --- |
| **SM 数量** | `20 SMs` | `16 SMs`（64GB）/ `14`（32GB）/ `8`（NX） | Persistent 默认 `P` 已通过 `cudaDevAttrMultiProcessorCount` 自动适配，**无需改代码** |
| **Max Warps / SM & Regs / SM** | `48w` / `65,536 regs`（`8 reg` 粒度） | **`48w` / `65,536 regs`（`8 reg` 粒度）** | 寄存器占用率换算表（`48w→40`, `36w→56`, `40w→48`）**完全一致** |
| **WMMA / PTX 指令兼容** | `sm_110` | `sm_87`（`>= sm_80`） | `mma.sync.aligned.m16n8k16`、`ldmatrix.m8n8.x4`、`bar.red.popc` **100% 原生兼容** |
| **统一 L1 + SMEM / SM** | **`256 KB`**（max SMEM `228 KB`） | **`192 KB`**（max SMEM `164 KB`，档位止于 `164 KB`） | **最大差异点！** 同 SMEM 占用下，Orin 剩余 L1 整整少 **`64 KB`** |
| **硬件 Barriers / SM & Max CTAs** | `24 barriers` / `24 CTAs` | **`16 barriers` / `16 CTAs`** | `bar=3` 下 Orin 最多 `floor(16/3) = 5 CTAs/SM`（`4R+4D @ c6` 会被截断为 `5 CTAs/SM`） |
| **L2 Cache 大小** | **`32 MB`** | **`4 MB`**（**小 `8×`**） | **第二大差异点！** `111k` 高斯工作集（`~12–15 MB`）在 Orin 上溢出 L2 直打 LPDDR5 |

基于上述精确差异，迁移到 **Orin（`sm_87`）** 时：

- **[继续适用]**：
  - 整套 v8 代码（`fusion_contract.cuh`、`deform_mlp_v8_device.cuh`、`raster_b32_device.cuh`、`fused_v8_kernels.cu`）可直接针对 `-arch=sm_87` 编译运行，无需改写 PTX；
  - `M=64, H=64` 寄存器级 `4×` 权重复用、无 bank conflict SMEM 布局、Persistent 双独立游标与默认 `P = SM数 × active_ctas` 全部直接适用；
  - 寄存器占用率包络（`40/48/56/64 regs`）完全一致。
- **[需要改变的方案与配置（Orin 专属 4 点调整）]**：
  1. **核心配置甜点大概率从 `m64_c4` 回撤至 `m64_c3` 或 `m32_c4`**：
     - 当前 Thor 冠军 `pers_r8_b64_m64_fp16_c4` 占 `150.5 KB` SMEM（进 `164 KB` 档）：在 Thor（`256 KB`）上还剩 `92 KB` L1，足够吸收 `36 KB` 栈帧和权重；但在 **Orin（`192 KB`）上仅剩 `28 KB` L1**，`36 KB` 栈帧会直接溢穿 L1 打向 `4 MB` L2！
     - 因此在 Orin 上应优先重测 **`pers_r8_b64_m64_fp16_c3`**（`112.9 KB → 132 KB` 档，保 **`60 KB` L1** 且 **`0 B` spill**）与 **`pers_r8_b32/b64_m32_fp16`**（`77.5–82.5 KB → 100 KB` 档，保 **`92 KB` L1** + `48w` 满占用）；在 Deform 主导负载下可启用 Phase 4 已验证的 **协同 `8R+8D` `kColSplit` @ `c3`**（`48w` + `60 KB` L1 + Local Sectors `-69%`）；而 Thor 上盈利的 `4R+4D M=64 c6`（仅 `28 KB` L1、`667.6 MB` L2，且受 Orin `16 barriers` 截断为 `5 CTAs/SM`）不适用于 Orin。
  2. **Orin `4 MB` L2 下，Persistent Raster 游标需强化 2D 空间局部性**：
     - 当前 `atomicAdd(raster_cursor, 1)` 按行扫描单 tile 领取，在 Thor `32 MB` L2 下命中率仍达 `88%`；但在 Orin `4 MB` L2 下，不同 SM 拉开几行就会反复把同一批高斯从 LPDDR5 重复读入 L2。
     - 迁移 Orin 时，建议将 Raster 游标改为 **2D Morton / Z-order 曲线映射** 或 **每次 `atomicAdd` 领取一个 `2×2` 超 tile 块**，把多 SM 并发访问的高斯工作集压缩在 `4 MB` L2 内，显著减少 DRAM 流量。
  3. **更激进地保护 LPDDR5 带宽（`FP16` 权重/输出流式化）**：
     - Orin（`204 GB/s` LPDDR5）对全局内存流量远比 Thor 敏感；`M=64, FP16` 把 L2 流量砍掉 `-69%` 的收益在 Orin 上会被进一步放大，且对 Deform 写回加 `__stcs`、对 Raster 输入走只读缓存（`__ldg`）收益更明显。
  4. **面向更大算力数据中心 GPU（如 `sm_90` Hopper / `sm_100` Blackwell）的补充提示**：
     - SM 数增至 `100+`、共享内存同样为 `228 KB`、`32–64 MB+` L2，此时单帧 `5,440` Raster tiles / `1,743` Deform tiles 均分到 `100+` SM 上每 SM 仅剩十余个 tile，**Persistent 单次 `atomicAdd` 争用会上升**（需改为批量领取或分层游标），且可利用 TMA / Warp Specialization（`setmaxnreg` 动态为 Raster/Deform 分配不同寄存器上限——彻底消除 `8R+4D` 被 `40 regs` 统一卡死的问题！）。
