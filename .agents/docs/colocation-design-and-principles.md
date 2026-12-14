# Deform + Raster Colocation 参数配置、硬件约束与优化准则

> 本文档整合融合内核的编译/运行期参数体系、4DGS 代表性实测里程碑、硬件约束与 4 级优化优先级、Thor vs Orin 分设备硬件包络，以及三模型 Colocation 选型推演框架。完整 57 组历史网格与 15 组原始 `ncu` 表见 [archive/fused-v8-results.md](archive/fused-v8-results.md)、[archive/fused-v8-fp32-4r4d-and-d8-results.md](archive/fused-v8-fp32-4r4d-and-d8-results.md)、[archive/thor-fused-bottleneck-attribution.md](archive/thor-fused-bottleneck-attribution.md) 与 [archive/fused-v8-design-principles-and-scaling.md](archive/fused-v8-design-principles-and-scaling.md)。

---

## 1. Colocation 架构与参数配置体系

### 1.1 Fusion-Ready 核心契约（`csrc/include/fusion_contract.cuh`）
所有参与同 CTA / 同 SM 并发的 Raster 与 Deform 设备函数必须满足：
- **独立 `Scratch` 结构体**：Raster 与 Deform 各自持有隔离的 SMEM 布局，不互相污染；
- **静态命名 Barrier 隔离**：固定 `kRasterBarId = 1`、`kDeformBarId = 2`，**严禁调用 `__syncthreads()`**，全核硬件 barrier 严格控在 **`bar == 3`**（避开早期 `v7 d8` 触发 `16 barriers` 锁死 `1 CTA/SM` 的占用率悬崖）；
- **单 tile 设备函数接口**：同一套设备函数无缝挂入 standalone、Static 配对与 Persistent 双游标三种外壳。

### 1.2 编译期变体维度（`loader.py` / `csrc/fused_v8_kernels.cu`）

| 维度 | 可选配置 / 宏 | 语义与作用 |
| --- | --- | --- |
| **调度外壳** | `static` vs `pers`（Persistent） | `static` 启动 `gridDim.x = raster_tiles` 并做 `candidate_aware` 1:1/分组配对；`pers` 启动常驻 CTA，Raster 与 Deform 各自通过独立 `atomicAdd` 全局游标动态领 tile |
| **异构 Warp 配比** | `8R+4D` (`384t`)、`4R+4D` (`256t`)、`8R+8D` (`512t`)、`4R+8D` (`384t`) | 控制 SM 内 Raster 与 Deform 的 warp 切分比例；`8D` 共享单份 `DeformScratchV8`，支持 `kColSplit`（`d8c`，保 `4×` 权重复用）与 `kRowSplit`（`d8`，降复用至 `2×`） |
| **Raster Batch** | `b32` / `b64` | 单批 SMEM `1,280 B` / `2,560 B`；`r8` 下 `b64` 可压低 `barrier` stall `-23%~-27%`，`r4` 下 `b32` 最优 |
| **Deform 行块与分片** | `M ∈ {16, 32, 64}`、`ChunkRows` (`H`, 默认 `= M`) | 决定寄存器级权重复用倍数（`M=64, H=64` 达 `4×`）与 SMEM 体积（`M=32` `17.5 KB`、`M=64` `34.9 KB`） |
| **Backbone 精度** | `fp32` / `fp16` / `bf16` | `fp32` 严格 `0.00e+00` bit-exact；低精度首选 `fp16`（RMSE 优于 `bf16` 约 `4.5×`） |
| **占用率引导** | `c2..c6`（`__launch_bounds__(Threads, min_blocks)`） | 强制每线程寄存器上限，主动权衡 `Occupancy (Warps/SM)` vs `Register Spill` |

### 1.3 运行期参数（`ext.forward` / `bench.py`）
- **`blocks`**（默认 `0`）：`Static` 下 `0` 表示 `raster_tiles`（`5,440`）；`Persistent` 下 `0` 表示默认 `P = SM数 × active_ctas_per_sm`（实测即平台最优点，不足线性降速、超发无收益）。
- **`mode ∈ {0..5}`**（默认 `2`）：`0` 融合壳内仅跑 Raster、`1` 融合壳内仅跑 Deform、`2` 完整融合、`3` 独立核串行、`4` 独立 Raster、`5` 独立 Deform。用于量化**壳内资源惩罚** \(\Delta_{\text{env}}\) 与**动态争用代价**。
- **`candidate_aware`**（默认 `True`）：仅在 `Static` 且 `gridDim.x == raster_tiles` 时生效，按 `raster.offsets` 候选高斯数把额外/稀疏 Deform tile 映射到重 Raster CTA。
- **`profile`**（默认 `False`）：开启后记录每 CTA 的片上 `clock64()` 起止时间戳，计算精确 `overlap% / R-only% / D-only%`（正式测延迟时保持 `False`）。
- **辅助接口**：`ext.resources()` 与 `ext.standalone_resources()` 返回 `[regs, static_smem, dyn_smem, threads, active_ctas_per_sm]`。

---

## 2. 4DGS Colocation 代表性实测里程碑（Thor `sm_110`）

- **测试条件**：NVIDIA Thor（`sm_110`, 20 SMs, CUDA `13.0`, 未锁频，`~1.386 GHz`），`inputs/flame_steak_cam00_5f.pt`（5 帧中位数，\(N = 111{,}525\)，`1352×1014`，`warmup=10, iters=50`），`ncu` 采集 frame `000`。

| 定位 / 变体名 | `solo_R` + `solo_D` (之和) | **融合耗时 (`mode=2`)** | **纯 Fuse 收益 (vs 同版 Solo)** | vs `v7_wide` (`6.833 ms`) | 资源 (`Regs / Spill / CTA(W) / 剩 L1`) | 关键 `ncu` (`Occ / L1% / Global Ld / L2 MB / Local`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 原默认 `tensor_v7_ca` | `3.91 + 4.90` (`8.81`) | `8.301 ms` | `1.061×` | `0.823×` | `40 / 24,48B / 4 (48w) / 156 KB` | `— / 94.8% / 168M / 1550 MB / 1.56M` |
| 原最优 `tensor_v7_ca_wide` | `3.08 + 4.90` (`7.98`) | `6.833 ms` | `1.167×` | `1.000×` | `40 / 24,48B / 4 (48w) / 124 KB` | `79.0% / 94.9% / 153.2M / 1356 MB / 1.56M` |
| **v8 FP16 总冠军 `pers_r8_b64_m64_fp16_c4`** | `2.23 + 1.93` (`4.16`) | **`3.448 ms`** | **`1.206×` (`-17.1%`)** | **`1.982×` (`-49.5%`)** | `40 / 68,56B / 4 (48w) / 92 KB` | **`95.5% / 75.9% / 30.4M / 484 MB / 2.38M`** |
| **v8 FP32 无损冠军 `pers_r8_b32_m64_fp32_c4`** | `2.27 + 2.44` (`4.71`) | **`3.954 ms`** | **`1.190×` (`-16.0%`)** | **`1.728×` (`-42.1%`)** | `40 / 48,48B / 4 (48w) / 92 KB` | **`95.2% / 80.2% / 36.4M / 610 MB / 8.20M`** |
| v8 `4R+4D` FP16 `static_r4_b32_m32_fp16_c5` | `2.57 + 2.61` (`5.18`) | `3.978 ms` | **`1.302×` (`-23.2%`)** | `1.718×` | `48 / 0,0B / 5 (40w) / 156 KB` | `70.6% / 74.0% / 51.5M / 793 MB / 0` |
| v8 `4R+4D` FP32 `pers_r4_b32_m64_fp32_c6` | `2.57 + 2.44` (`5.01`) | **`4.173 ms`** | `1.201×` (`-16.7%`) | `1.638×` | `40 / 48,48B / 6 (48w) / 28 KB` | `90.4% / 69.5% / 36.3M / 668 MB / 8.20M` |
| v8 协同 `8R+8D` `pers_r8_d8c_b64_m64_fp32_c3` | `2.23 + 2.31` (`4.54`) | `4.444 ms` | `1.021×` | `1.538×` | `40 / 152,192B / 3 (48w) / 124 KB` | `86.5% / 71.4% / 36.7M / 610 MB / 2.51M` |
| *反例：静态错配 `static_r8_b64_m64_fp16_c3`* | `2.23 + 1.93` (`4.16`) | `4.572 ms` | **`0.909×`（负收益）** | `1.494×` | `56 / 4,4B / 3 (36w) / 124 KB` | `50.0% / 55.4% / 30.5M / 582 MB / 88K` |

- **距离理论下界 \(\max(R, D) = 2.226\text{ ms}\) 的剩余 `1.222 ms` 缺口拆解**：SM Warp 池拆分惩罚（`~0.5–0.6 ms`，单侧可用 warp 少于 solo）+ 残余共享通路争用（`~0.4–0.5 ms`，`L1/TEX 75.9%` + `short_scoreboard 3.91` + `barrier 3.74`）+ 工作量非对称尾段空转（`~0.2 ms`，`15.4%` 非重叠）。

---

## 3. 通用硬件约束、优化优先级与 Tradeoff 方法

### 3.1 直接 Fuse 生效的两个硬前提与资源守恒律下界
1. **前提 A（共享瓶颈留出余量）**：若任一单算子已打满共享数据通路（如原 `v7` Deform 独占 `98.5%` L1/TEX），直接融合只会正面碰撞。两算子同 SM 并发的共享资源物理下界遵循资源守恒律：
   $$T_{\text{bound}} = \max\!\Big(T_R,\; T_D,\; \text{L1\_eq}(R) + \text{L1\_eq}(D),\; \text{OffL2\_eq}(R) + \text{OffL2\_eq}(D)\Big)$$
   其中 \(\text{L1\_eq} = T \times \text{L1/TEX\%}\)，\(\text{OffL2\_eq} = \text{Off-L2 Miss Bytes} / \text{BW}_{\text{mem}}\)。
2. **前提 B（调度与 tile 比例解耦）**：当 `deform_tiles` 与 `raster_tiles` 比例悬殊（如 `M=64` 的 `1:3.12`）或权重需跨 tile 热驻 L1 时，必须用 **Persistent 双独立 `atomicAdd` 游标** 替代 Static 1:1 配对（实测重叠率 `26.6% → 84.6%`，L1 命中 `+15–19 pp`，L2 流量再降 `-28%~-42%`）。

### 3.2 4 级硬件约束优化优先级（跨配置实证排序）

$$\textbf{P1 算法级寄存器权重复用} \;>\; \textbf{P2 Occupancy (36–48w) 与调度解耦} \;>\; \textbf{P3 轻度 Spill 与 L1 Carveout} \;>\; \textbf{P4 异构 Warp 配比与 Raster Batch}$$

1. **P1（硬底线）：寄存器级权重复用优先于一切**
   - 铁证 1（`ChunkRows` 消融）：`m64_h32_c4` 虽多 `32 KB` L1 且近零 spill，却因复用从 `4× → 2×` 导致 `Global Ld +70.2%`，反慢 `+0.525 ms`；
   - 铁证 2（协同 `8D` 对比）：`kRowSplit` 虽清零 `Local Spill`（`0/0`）并拿到最低 L2（`539 MB`），却因复用减半导致 `Global Ld +55.7%`，反慢于 `kColSplit` `+0.270 ms`。
   - **准则**：即便是 L1 热命中也无法替代寄存器级权重复用，严禁为省 SMEM 或降 spill 破坏 `4×` 权重复用。
2. **P2（核心乘数）：高 Occupancy（`>= 36–48 warps/SM`）与 Persistent 解耦**
   - `<= 24 warps/SM` 全部崩塌（`r4_m64_c2` 虽 `0 spill / 156 KB L1` 却慢至 `7.420 ms`）；
   - `36w → 48w` 持续盈利（`pers_r8_b64_m64_fp16` `c3→c4` 降 `-0.384 ms`，`Eligible +47.9%`；`4R+4D FP32` `c4→c5→c6` 单调降 `4.794 → 4.307 → 4.173 ms`）。
3. **P3（软约束，带阈值）：容忍轻度 Spill 换取满占用**
   - 只要 `Local Sectors` 占总访存保持低位且 `L1/TEX < ~85%`，小栈帧可被 L1 吸收（`FP16 c4` `2.38M Local` 换 `-0.384 ms`）；协同 `8D kColSplit` 可进一步将 `Local Sectors` 压降 `-69.4%`（`8.20M → 2.51M`）。
4. **P4（负载精细匹配）：Warp 配比须与 `T_D : T_R` 匹配**
   - 均衡负载（`1:1`）下 `32R+16D`（`8R+4D c4`）最优，过度向 Deform 倾斜（`24R+24D` / `16R+32D`）会饿死 Raster 并发 tile 数导致 `27%–46%` 尾段空转；仅在 `solo_D >> solo_R` 时切向 `8R+8D` / `4R+8D`（`kColSplit`）或 **Dynamic Warp Re-specialization**（Raster 完成后借调空闲 warp 消费 `deform_cursor`）。

### 3.3 5 步 Tradeoff 权衡流程
1. **画精确硬件包络表**：基于目标 GPU 的 `cuda_occupancy.h` 算出各 `(Threads, CTA/SM)` 的 `(Regs, SMEM_bucket, 剩 L1, Barriers)` 悬崖；
2. **先锁单算子最小访存再融合**：用 Solo + `ncu` 压低 Global/SMEM 流量，严格遵守 `fusion_contract.cuh`；
3. **主动扫描 `Occupancy × Spill` 拐点**：不迷信 `0 B spill`，用 `__launch_bounds__` 对比 `c3/c4/c5/c6`；
4. **用 `clock64()` 重叠率与 `mode=0/1` 选调度与配比**；
5. **用 `ncu` 闭环盯死 5 指标**：`L1/TEX%`、`Global/Local Sectors`、`SMEM WF & BC`、`Eligible/SMSP`、Top-5 Stalls。

---

## 4. 分设备硬件包络与适配准则（Thor vs Orin）

> 以下按硬件差异明确区隔“Thor 特化边界”与“Orin 迁移调整”，避免跨设备误用调参结论（硬件详细参数见 [environments.md](environments.md)）。

### 4.1 NVIDIA Thor（`sm_110`）实测边界
- **L1 挤压底线**：`256 KB` 统一 L1+SMEM + **`32 MB` L2** 兜底，使 `4R+4D M=64 c6` 即便把剩 L1 压至 `28 KB` 仍以满占用净赚；`8R+4D M=64 c4` 保留 `92 KB` L1 为最优甜点。
- **短 CTA 提前补位效应**：仅在 `4R+4D @ c4/c5` 等单侧 Raster warp 偏少场景，Static 短 CTA 可借 Thor 退役期提前接纳新 CTA（达 SMEM 槽上限）略快于 Persistent；其余场景 Persistent 完胜。
- **Barrier 上限宽松**：`24 barriers/SM` 下 `bar=3` 容 `8 CTAs/SM`，完全不构成限制。

### 4.2 NVIDIA Jetson AGX Orin（`sm_87`）迁移调整（4 项必改要点，待实测复核）
- **[直接兼容]**：整套 v8 代码（WMMA、`ldmatrix`、`bar.red.popc`、PTX `cp.async`）、寄存器粒度（`48w→40, 40w→48, 36w→56`）、`4×` 权重复用与 Persistent 默认 `P = SM × active_ctas` 全部原生兼容。
- **[必须调整]**：
  1. **配置甜点从 `m64_c4` 回撤至 `m64_c3` / `m32_c4` / `d8c c3`**：Orin 统一 L1+SMEM 仅 `192 KB`（少 `64 KB`），`m64_c4`（`150.5 KB` SMEM）在 Orin 上仅剩 `28 KB` L1 且 L2 只有 `4 MB`，`36 KB` 栈帧会溢穿至 LPDDR5；应首选 **`pers_r8_b64_m64_fp16_c3`**（保 `60 KB` L1 + `0 B` spill）、**`pers_r8_b32/b64_m32_fp16`**（保 `92 KB` L1 + `48w`），Deform 重负载下启用 **`8R+8D d8c c3`**（`60 KB` L1 + `Local -69%`）。
  2. **Barrier 截断**：Orin 仅 `16 barriers/SM`，`bar=3` 最多驻留 `5 CTAs/SM`（Thor 上的 `4R+4D c6` 会被截断为 `5 CTAs/SM`）。
  3. **强化 Raster 2D L2 局部性**：Orin `4 MB` L2 无法整帧装下 `111k` 属性，Persistent Raster 游标建议升级为 **2D Morton / Z-order** 或 **`2×2` 超 tile 批量领取**。
  4. **激进保护 LPDDR5 带宽**：强制 FP16 权重存储、Deform 宽输出写回启用 `__stcs`、Raster 只读属性走 `__ldg`。

---

## 5. 多模型 Colocation 路线定量推演（Thor `sm_110`, \(N=111{,}525\)）

在不新写 Colocation 内核的前提下，将 Step 1–3 实测的三模型 Deform 硬件画像与同快照 \(N = 111{,}525\) 的既有 `Raster v8` 基准（`r8_b64`: \(T_R = 2.226\text{ ms}\)、\(\text{L1\_eq}(R) = 0.937\text{ ms-eq}\)、\(\text{OffL2\_eq}(R) \approx 0.13\text{ ms-eq}\)、`SMEM = 2.56 KB`；`r4_b32`: \(T_R = 2.570\text{ ms}\)、\(\text{L1\_eq}(R) = 0.605\text{ ms-eq}\)、`SMEM = 1.28 KB`）并排，按资源守恒律（Thor 实测有效片外带宽 \(\text{BW}_{\text{mem}} \approx 200\text{ GB/s}\)）：

$$T_{\text{bound}} = \max\!\Big(T_R,\; T_D,\; \text{L1\_eq}(R) + \text{L1\_eq}(D),\; \text{OffL2\_eq}(R) + \text{OffL2\_eq}(D)\Big)$$

### 5.1 三模型候选路线资源守恒律定量对比表（搭配 `Raster r8_b64 = 2.226 ms`）

| 模型与候选方案 | \(T_D\) (ms) | 负载比 \(T_D / T_R\) | Solo 串行和 \(T_R+T_D\) | 零争用上限 | \(\text{L1\_eq}(R+D)\) | \(\text{OffL2\_eq}(R+D)\) | **守恒律下界 \(T_{\text{bound}}\)** | 理论加速上限 | 合并 SMEM / 并发可行性（Thor `256 KB`） |
| --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: | --- |
| **4DGS** Fused v8 `m64_fp16`（实测闭环） | 1.932 | `0.87×` | `4.158 ms` | `1.868×` | `2.488 ms` | `0.25 ms` | **`2.488 ms`**（实测 `3.448 ms`） | `1.67×`（实测 `1.206×`） | `37.5 KB` → `4 CTA/SM (48w)`, 剩 `92 KB` L1 |
| **E-D3DGS** Serial `prefix_fp16` | 9.024 | `4.05×` | `11.250 ms` | `1.247×` | `3.587 ms` | **`9.08 ms`** | **`9.08 ms`（淘汰）** | 劣于 Fused 串行 `6.14 ms` | 片外带宽打满（`1.79 GB` Miss），零并发余量 |
| **E-D3DGS** Fused `v2_m32` 全核并发 | 3.911 | `1.76×` | `6.137 ms` | `1.569×` | `3.670 ms` | `0.45 ms` | **`3.911 ms`**（`r4` 亦 `3.911`） | `1.57×` | `40.4 KB` → `4 CTA/SM`, 剩 `92 KB` L1；但 `16.9M` Bank 冲突且 `1.76×` 尾段空转 |
| **E-D3DGS** `v8_split` Coarse 并发 + Fine Solo + Merge | `1.770`（合核）+ `2.242`（尾） | `0.80×`（合核段） | `6.162 ms` | `1.38×`（段内） | `2.541 ms`（合核段） | `0.25 ms`（合核段） | 合核 `2.54 ms`（实测同构 **`3.45 ms`**）+ 尾段 `1.85–2.24 ms` ≈ **`5.30–5.69 ms`** | 实测口径 **`1.08–1.16×`** | **`37.5 KB` 直接复用 `pers_r8_b64_m64_fp16_c4`**，零风险 |
| **D3DGS** Serial `mlp_nocat_fp16` | 10.016 (`ncu 9.22`) | `4.50×` | `12.242 ms` | `1.222×` | `2.545 ms` | **`9.37 ms`** | **`9.37 ms`（淘汰）** | 劣于 Fused 串行 `8.35 ms` | 片外带宽打满（`1.85 GB` Miss）；即使理想融合 ReLU 仍有 `4.98 ms` 片外底 |
| **D3DGS** Fused `v8 m64_d8c` 全核并发（无切尾） | 6.128 | `2.75×` | `8.354 ms` | `1.363×` | **`6.606 ms`**（`r4`: `6.274`） | `0.26 ms` | **`6.606 ms`**（`r4`: `6.274 ms`） | `1.26×`（`r4`: `1.39×`） | `70.1 KB` → `3 CTA/SM (48w 8R+8D / 36w 4R+8D)`, 剩 `45 KB` L1；但 Raster 空转 `~64%` |
| **D3DGS** Fused `v8 m64_d8c` + **横向切高斯（~36% 并发 + ~64% Solo）** | `2.21`（并发）+ `3.92`（Solo） | `~1.0×`（合核段） | `8.354 ms` | `1.363×` | `2.98 ms`（合核段） | `0.26 ms` | 合核 `2.98 ms`（预计 `~3.4–3.6 ms`）+ Solo `3.92 ms` ≈ **`7.3–7.5 ms`** | 预计 **`1.11–1.14×`** | `70.1 KB` → `3 CTA/SM`，零中间写回税（`25.1 MB`），连续比例可调 |
| **D3DGS** 纵向分段 `split_4_4` (`<0,4>` 并发 + `<4,8>` Solo) | `2.552`（并发）+ `3.983`（Solo） | `1.15×`（合核段） | `8.685 ms` | `1.33×` | `3.244 ms`（`r4`: `2.912`） | `0.51 ms`（合核） | 合核 `3.24 ms`（预计 `~3.7–3.9 ms`）+ Solo `3.98 ms` ≈ **`7.7–7.9 ms`** | 预计 **`1.06–1.08×`** | 仍占 `70.1 KB` SMEM（未省占空），且多付 `+129 MB / +0.33 ms` 切层税 |
| **D3DGS** 纵向分段 `split_2_6` (`<0,2>` 并发 + `<2,8>` Solo) | `1.108`（并发）+ `5.407`（Solo） | `0.50×`（合核段） | `8.681 ms` | `1.15×` | **`1.907 ms`**（无 L1 碰撞） | `0.51 ms` | 合核 `2.23 ms`（预计 `~2.6–2.8 ms`）+ Solo `5.41 ms` ≈ **`8.0–8.2 ms`** | 预计 **`1.02–1.04×`** | Seg 1 过短未能充分覆盖 Raster，且 `+0.33 ms` 切层税吃掉大半收益 |

> 注：Deformable-3D-Gaussians 的 `d3dgs_prefix_solo` 仅 `0.155 ms`（`L1_eq = 0.051 ms`），可在副 CUDA Stream 上与 `raster_prepare` 重叠执行，不进入核心 Colocation 瓶颈。

### 5.2 逐模型下一阶段 Colocation 决策建议

1. **共性铁律——彻底排除“跳过多层融合、直接在单层串行 GEMM 中插入 Raster”**：
   - 在 \(N = 111{,}525\) 下，E-D3DGS（`1.79 GB` Miss, `9.08 ms` 下界）与 Deformable-3D-Gaussians（`1.85 GB` Miss, `9.37 ms` 下界）的 Serial 路径均彻底打死 Thor `~200 GB/s` 片外 LPDDR5X 带宽，**连理论最优下界都慢于“Fused Deform + Raster 顺序执行”（`6.14 ms` / `8.35 ms`）**。多层片上融合永远是 Colocation 的第一前置条件。

2. **`E-D3DGS` 推荐路线（两档递进）**：
   - **短期首选（零风险、立刻落地）——单分支拆分 `v8_split` Colocation**：将 Coarse 分支直接挂入已验证的 `pers_r8_b64_m64_fp16_c4` 外壳与 Raster 同核并发（实测同构耗时 `3.45 ms`，且 Frame \(t\) 出图延迟最小化），再由 Fine 单分支 Solo 执行并将 `residual_activate` 融合进 Fine 尾写回（省去独立 `0.465 ms` merge kernel 与一半中间流量），预计端到端 **`~5.30 ms`**（vs 顺序 `6.14 ms` 提速 **`~1.16×`**，vs Serial+Raster `11.25 ms` 提速 **`2.12×`**）。
   - **长期天花板——补齐 `v8_dual`（消除 `v2_m32` 的 `16.9M` SMEM Bank 冲突与 `v8_split` 的中间落盘）+ 横向切高斯（`split_deform_tail`）或 Dynamic Warp Re-specialization**：预计可将双分支 Solo 压至 `~3.4–3.6 ms`，再通过 `~55%` 高斯并发 + `~45%` Solo 排空将端到端压至 **`~4.9–5.1 ms`**（vs 顺序提速 `~1.20–1.25×`）。

3. **`Deformable-3D-Gaussians`（Blender `D8/W256`）推荐路线**：
   - **明确首选——全 8 层紧凑融合 `d3dgs_fused_v8_m64_d8c` + 横向切高斯（`split_deform_tail`）或 Persistent Dynamic Warp Re-specialization**（配 `8R+8D` / `4R+8D` @ `3 CTA/SM`, `70.1 KB` SMEM, `45 KB` 剩 L1）：
     - 相比 `split_4_4` / `split_2_6` 纵向分段，横向切高斯**零中间激活带宽税**（保 `25.1 MB` 片外流量而非 `154.4 MB`）、**无额外 `[N, 256]` 全局缓冲**、支持按场景分辨率连续微调并发高斯比例 \(f \approx T_R / T_D\)（本场景 \(f \approx 36\%\)）以同时兼顾 Frame \(t\) 出图延迟与尾段全速排空，预计端到端 **`~7.3–7.5 ms`**（vs 顺序 `8.35 ms` 提速 `~1.12–1.14×`，vs 上游融合+Raster `19.6 ms` 提速 **`~2.6×`**）；若进一步实现 Dynamic Warp Re-specialization（Raster 完毕后借调空闲 warp 切入 `8D` Deform），有望向 `6.6–6.9 ms` 逼近。
   - **为什么纵向分段（`4+4` / `2+6`）在本场景屈居次选**：实测证明纵向切层并未降低 `d3dgs_fused_v8` 的 SMEM（仍为 `67.6 KB`）或寄存器（`64`），且每层 `256×256` 权重（`128 KB`）本就大于 `3 CTA/SM` 剩余 L1（`45 KB`），切段未带来 L1 命中红利反而新增 `+129 MB / +0.33 ms` 片外税；纵向分段仅在小规模 \(N \le 30\text{k}\)（中间激活可全驻 Thor `32 MB` L2）时才具备与横向切分竞争的条件。
   - **Orin（`sm_87`, `192 KB` L1+SMEM, `4 MB` L2）迁移预判**：Orin 上 `70.1 KB` SMEM 仅容 `2 CTA/SM`（留 `52 KB` L1），且 `4 MB` L2 下纵向分段的 `54.5 MB` 中间激活惩罚进一步放大；因此 Orin 上更应坚定选择 **全 8 层紧凑 `v8`（评估 `M=32 35 KB` 换高并发 vs `M=64 70 KB` 保 `4×` 复用）+ 横向切高斯**。


---

## 6. 多模型 Colocation 实测闭环（Thor `sm_110`, E-D3DGS `v8_dual` & D3DGS `4R+8D`）

- **测试条件**：NVIDIA Thor（`sm_110`, 20 SMs, CUDA `13.0`, 未锁频, 空闲 `0%`），`inputs/flame_steak_cam00_5f.pt`（5 帧中位数，\(N = 111{,}525\)，`1352×1014`）+ `synthetic_deform_inputs.py`（`seed=42`）；主口径为 CUDA Graph 整段总耗时（`warmup=10, iters=50`），`ncu --clock-control none` 采集 frame `000`；D3DGS 核心口径为 **MLP + Raster**（`d3dgs_prefix_solo` `0.155 ms` 单独附注）。详细任务记录见 [tasks/multi-model-colocation-impl.md](../tasks/multi-model-colocation-impl.md)。

### 6.1 E-D3DGS `v8_dual` Colocation 实测（`csrc/ed3dgs_coloc_v8_kernels.cu`）

| 变体 | 资源 (`Regs / Stack / Spill / SMEM / CTA(W)`) | `mode=4` R Solo | `mode=5` D Solo | `mode=3` 串行 | `mode=0` (\(\alpha_R\)) | `mode=1` (\(\alpha_D\)) | **Full-N (`es=0`)** | `es=1, min=0` | `es=1, min=200` | `es=3, min=0` | K1 Overlap% (`es=0→1`) | 最优加速 (vs 同版 `mode=3` / vs 最优串行 `6.010`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `r8_b64 c4` (`8R+4D`) | `40 / 16 B / 44,40 B / 37.4 KB / 4 (48w)` | `2.247` | `3.648` | `6.010` | `2.673` (`1.190`) | `5.091` (`1.396`) | `5.837` | `5.324` | `5.322` | **`5.307`** | `58.8% → 98.5%` | `1.133×` / `1.133×` |
| `r4_b32 c4` (`4R+4D`) | `64 / 0 B / 0,0 B / 36.1 KB / 4 (32w)` | `2.557` | `3.645` | `6.320` | `3.857` (`1.508`) | `4.472` (`1.227`) | **`5.096`** | `5.101` | `5.102` | `5.197` | `97.3%` (`R:2.7%`) | `1.240×` / `1.179×` |
| `r4_b32 c5` (`4R+4D`) | `48 / 16 B / 24,28 B / 36.1 KB / 5 (40w)` | `2.557` | `3.647` | `6.321` | `3.300` (`1.291`) | `4.530` (`1.242`) | **`4.902`** | `5.009` | `4.906` | `5.020` | `91.4% → 97.9%` | `1.289×` / `1.226×` |
| **`r4_b32 c6` (`4R+4D`)** | **`40 / 24 B / 48,44 B / 36.1 KB / 6 (48w)`** | `2.558` | `3.649` | `6.320` | `3.043` (`1.189`) | `4.292` (`1.176`) | **`4.692`** | `4.726` | `4.695` | `4.735` | **`92.6%`** `→ 97.5%` | **`1.347×` / `1.281×`** |

- **`ncu` 核心归因**：
  - 冠军 **`r4_b32 c6` (`es=0`)**：`Dur = 4.786 ms`, `Occ = 93.5%`, `SM = 64.0%`, `Ten = 15.8%`, `L1/TEX = 76.6%`, `GLd = 33.19M`, `Loc = 0.46M/1.30M`, `L2 = 1,011 MB (93.8%)`, **`Off-L2 Miss = 87.1 MB`**。`4R+4D c6` 借 `r4_b32` 低 `L1_eq` 与半数 Raster warp，把 Deform 拉满至与 Solo 相同的 `24w`（\(\alpha_D\) 从 `1.396` 降至 `1.176`），单核达成 `92.6%` 重叠且免付切核开销，反超 `8R+4D c4 + es=1` 达 `-0.615 ms`。
  - **`r8_b64 c4` (`es=0 → es=1`)**：`ncu` 从 `5.976 ms`（`Occ 71.2%`）降至 **`3.547 ms (K0, Occ 97.1%) + 1.913 ms (K1 solo_deform, 0 spill)` = `5.460 ms`**，正面验证 \((\alpha_D - 1) \cdot T_{\text{tail}}^{\text{solo}} > \delta_{\text{exit}}\)；`r4_b32 c6` 上小尾段（`10.9%`）则由 `min_stop_tiles = 200` 精准过滤。

### 6.2 D3DGS `4R+8D` Colocation 实测（`csrc/d3dgs_coloc_v8_kernels.cu`）

| 变体 | 资源 (`Regs / Stack / Spill / SMEM / CTA(W)`) | `mode=4` R Solo | `mode=5` D Solo (Pers) | `mode=3` 串行 | `mode=0` (\(\alpha_R\)) | `mode=1` (\(\alpha_D\)) | **Full-N (`es=0`)** | `es=1, min=0` | `es=1, min=400` | `es=3, min=0` | K1 Overlap% (`es=0→3`) | 最优加速 (vs 同版 `mode=3` / vs 最优串行 `8.131`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`r4_b32_m64_d8c c3`** | **`56 / 32 B / 24,64 B / 68.9 KB / 3 (36w)`** | `2.557` | **`5.884`** | `8.483` | `4.867` (`1.903`) | `6.827` (`1.160`) | **`7.615`** | `7.695` | `7.618` | `7.695` | **`98.7%`** `→ 99.0%` | **`1.114×` / `1.068×`** |
| `r4_b32_m64_d8c c2` | `80 / 0 B / 0,0 B / 68.9 KB / 2 (24w)` | `2.559` | `5.884` | `8.481` | `6.961` (`2.721`) | `6.282` (`1.068`) | `9.618` | `9.625` | `9.627` | **`7.901`** | `70.7% → 99.2%` | `1.073×` / `1.029×` |

> 附注：D3DGS `d3dgs_prefix_solo` 耗时 `0.155 ms`（可与 `raster_prepare` 重叠），不计入上表 **MLP + Raster** 核心口径；若按历史静态 `r8_b64 (2.226) + static m64_d8c (6.128) = 8.354 ms` 计，`c3` (`7.615 ms`) 提速 `1.097×`。

- **`ncu` 核心归因**：
  - **`c3` `56 regs` 惩罚量化（`mode=1`）**：`Dur = 6.933 ms`（Graph `6.827 ms`，\(\alpha_D = 1.160\)），`Loc = 19.80M ld / 1.06M st` 全由 L1/L2 吸收（`L2 Hit 99.04%`, `Off-L2 Miss = 26.6 MB` 仅增 `+1.5 MB`）。
  - **冠军 `c3` (`es=0`)**：`Dur = 7.714 ms`, `Occ = 73.9%`, `SM = 49.6%`, `Ten = 26.1%`, `L1/TEX = 88.5%`, `Elig = 0.98`（较 `mode=1` `0.37` 暴涨 **`2.65×`**）, `Off-L2 Miss = 61.6 MB`。`12R` 将 `2.56 ms` Raster 自然拉伸至与 `24D` 同频完成（**`98.7%` 单核重叠**），仅在 `mode=1` 上叠加 `+0.78 ms` 即吞掉全部 Raster。
  - **双向早停与空尾核开销实测（`c2` `es=3`）**：`c2` 因 `8R` 过窄（\(\alpha_R = 2.721\)）致 Full-N 退化为 `9.618 ms`（`29.3%` R-only 尾段）；开启 `es=3` 后由 Deform 早停 Raster 交回 `9 CTA/SM` `solo_raster_tail`，`ncu` 拆分为 **`6.884 ms (K0, 0 spill, L1Hit 56.3%) + 1.061 ms (K1 solo_raster_tail, SM 74.6%) + 0.006 ms (K2 空 solo_deform_tail)`**，净赚 **`-1.717 ms`** 并实证全组一致退出空尾核仅耗时 **`6 µs`**。

### 6.3 三模型 Thor `sm_110` Colocation 最终横向总表（\(N = 111{,}525\), `1352×1014`）

| 模型 | 最优 Serial + Raster | 最优 Fused 串行 (`R + D`) | **Colocation 冠军配置** | **Colocation 实测** | vs 同版 `mode=3` | vs 最优 Fused 串行 | vs Serial + Raster | K1 Overlap% / Off-L2 Miss |
| --- | ---: | ---: | --- | ---: | :---: | :---: | :---: | :---: |
| **4DGaussians** (`W=128`, 5H) | `8.81 ms` (`v7` solo和) | `4.158 ms` (`r8_b64 + 4D`) | `pers_r8_b64_m64_fp16_c4` (`8R+4D c4`) | **`3.448 ms`** | **`1.206×`** | **`1.206×`** | `2.56×` (vs `v7`) | `84.6%` / — (`L2 484 MB`) |
| **E-D3DGS** (`W=128`, 双分支 5H) | `11.250 ms` (`prefix + r8`) | `6.010 ms` (`mode=3 r8+dual`) | `ed3dgs_coloc_v8_r4_b32_m64_fp16_c6` (`4R+4D c6, es=0`) | **`4.692 ms`** | **`1.347×`** | **`1.281×`** | **`2.398×`** | **`92.6%`** / **`87.1 MB`** |
| **Deformable-3D-Gaussians** (`D8/W256`, MLP+Raster) | `12.242 ms` (`nocat + r8`) | `8.131 ms` (`r8 + Pers m64_d8c`) | `d3dgs_coloc_v8_r4_b32_m64_d8c_c3` (`4R+8D c3, es=0`) | **`7.615 ms`** | **`1.114×`** | **`1.068×`** | **`1.608×`** | **`98.7%`** / **`61.6 MB`** |
