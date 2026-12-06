# Raster 小 Batch 与 Warp 级裁剪优化设计参考（Spec）

- **状态**：方向已确认 / 实施方案草案（待实现与实测验证）
- **适用仓库**：`gsplat-ca-bench`（目标设备 `thor`：`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 `tensor_v7_ca_wide` 基线）
- **涉及核心文件与符号**：
  - `csrc/mixed_tensor_v7_ca.cu`：`RasterScratch`、`RasterPixel`、`raster_sync`、`raster_done_count`、`gsplat_raster_device`、`GSPLAT_CA_MIXED_KERNEL`、`GSPLAT_CA_RASTER_KERNEL`
  - `loader.py`：`WIDE_WARP_SPLITS`、`VARIANTS`、`load_extension`
- **关联文档**：
  - [项目概览、脚本实现与运行方式](overview-and-usage.md)
  - [内核变体与超参说明](kernel-parameters.md)
  - [Thor 基线实验结果](thor-baseline-results.md)
  - [Thor 融合 Kernel 性能瓶颈定量归因报告](thor-fused-bottleneck-attribution.md)

---

## 1. 背景与定量动机

依据 [Thor 融合 Kernel 性能瓶颈定量归因报告](thor-fused-bottleneck-attribution.md)（测试条件：NVIDIA Thor `sm_110`，20 SMs，CUDA `13.0`，Driver `580.00`，未锁频，SM 频率约 `1.39 GHz`；输入 `inputs/flame_steak_cam00_5f.pt`，`N = 111,525`，`1352×1014`，`warmup=10, iters=50`）：

1. **当前最优融合基线与主瓶颈**：
   - `tensor_v7_ca_wide`（8 Raster warps + 4 Deform warps，`384 threads`，`40 regs/thread`，`25,196 B` static smem，`3 barriers`，`4 active CTAs/SM`）已将融合耗时从默认 `tensor_v7_ca` 的 `8.301 ms` 降至 **`6.833 ms`**（5 帧中位数，相对自身 `solo` 之和 `7.977 ms` 提速 **`1.167×`**）。
   - `ncu` 硬件计数器表明，`fused_wide` 的头号瓶颈依然是 **SM 内部 `L1/TEX + LSU/SMEM` 数据通路争用**（占总性能缺口约 `67%–73%`）：
     - `L1/TEX Throughput` 锁死在 **`94.89%`**；
     - `short_scoreboard`（主要由 SMEM / LSU 延迟触发）跃居 #1 Warp Stall（`4.35 cycles/inst`）；
     - 融合后 L1 命中率跌至 `75.29%`（`solo_d` 为 `83.91%`），L2 总流量放大 **`+30.2%`**（`1,042 MB → 1,356 MB`）。
2. **`gsplat_raster_device` 当前实现的结构性浪费**：
   - **SMEM 占用过大，挤压 Unified L1 Cache**：`GSPLAT_MIXED_WIDE_RASTER` 按 `kRasterTilePixels = 256` 整批加载，`RasterScratch` 固定占用 `10,240 B`（`256 × 40 B`，含 `xy: float2`、`conic_opacity: float4`、`rgbd: float4`）。叠加 `14,952 B` Deform SMEM 后，单 CTA 静态 SMEM 达 `25,196 B`，`4 CTAs/SM` 合计吃掉 **`100.8 KB/SM`**，直接挤压 L1TEX 缓存空间。
   - **高冗余 SMEM 读流量**：`solo_r_wide` 虽已将 Global Load Sectors 从 `23.53M` 降至 `8.61M`（`-63.4%`），但仍产生 **`34.80M` Shared Load Wavefronts** 并消耗 `48.50%` L1/TEX 吞吐。原因是每条 warp 无条件扫描批内全部 256 个高斯，即使高斯完全不与该 warp 覆盖像素相交也仍读取 SMEM 并做二次型求值。
   - **非紧凑的 Warp 像素映射**：当前 `index = tid + slot * RasterThreads` 导致每条 32-thread warp 覆盖行优先的 **`16×2`** 细长条（长宽比 `8:1`），极易被高斯误擦，不利于 warp 级空间裁剪。
   - **`r4` 变体（`wide_r4`）双重扫描与高寄存器开销**：`RasterThreads = 128`（`pixels_per_thread = 2`）时，`for (slot = 0; slot < 2)` 外套 `for (t = 0; t < 256)`，导致每个高斯从 SMEM 被重复读取两次且无裁剪；同时 `RasterPixel[2]` 在内循环驻留可重算坐标字段，推高寄存器至 `64 regs/thread`，使 `wide_r4`（`7.299 ms`）慢于 `wide`（`6.831 ms`）。
3. **全局收益天花板（须与 Deform 侧 P0 协同）**：
   - 按归因报告验证的 L1/TEX 吞吐守恒律，当前 `fused_wide` 中 Raster 占 `3.07 × 48.50% = 1.49 ms-eq`（**`23.6%`**），Deform 占 `4.90 × 98.47% = 4.82 ms-eq`（**`76.4%`**）。
   - 因此，**单做 Raster 侧优化**预期最多将 `fused_wide` 从 `6.83 ms` 压至 **`~5.9–6.2 ms`**（再降 `~0.6–0.9 ms`），但无法突破 Deform 壳内孤立下界 `5.44 ms`；要将融合耗时进一步打入 `4–5 ms` 区间，必须与归因报告 **P0**（Deform 跨 tile 权重复用削减 `144.54M` Global Load Sectors + 修复 `2.68M` SMEM Store Bank Conflicts）叠加。

---

## 2. 优化方向决策、非目标与已否决路线

### 2.1 已确认的优先优化方向
在不改动输入快照 `.pt` 契约与前端排序流程的前提下，优先在单 `16×16` tile 内落地并验证以下两种 **“寄存器常驻像素状态 + 小 Batch（`32`）+ `__ballot_sync` 保守椭圆裁剪”** 形态：
- **形态 1（`r8` 零寄存器增量版）**：`16×16` tile + `8 Raster warps + 4 Deform warps`（`384 threads`，每线程 \(P = 1\) 像素，每 warp 覆盖紧凑 `8×4` 区域）。
- **形态 2（`r4` 双像素裕度版）**：`16×16` tile + `4 Raster warps + 4 Deform warps`（`256 threads`，每线程 \(P = 2\) 像素，利用 `256 threads` 下 `64 regs/thread` 仍维持 `4 CTAs/SM` 的实测裕度）。

完成两种形态的计时与 `ncu` profile 后，再按第 6 节的量化准入门槛决定是否扩展至跨 tile 共享 sorted list 的更大 Tile Group（`32×16` / `32×32`）。

### 2.2 非目标
- 本阶段**不修改**前端投影/排序管线、`inputs/*.pt` 快照格式、`../4DGaussians` 仓库及 `/data/gsplat-wide-thor-20261103/assets/` 只读资产。
- 本阶段**不牺牲数值精度**（如 FP16 累加或有损快速 `exp` 近似），仍要求融合与独立算子保持 bit-exact（`rgb_max_abs_diff = 0.00e+00`，`mlp_max_abs_diff = 0.00e+00`）。
- 本阶段不包含 Deform MLP 权重复用改造与 `d8` 的 `16 barriers` 修复（分别作为独立优化项推进，但本设计需为其预留资源与架构接口）。

### 2.3 已评估并明确排除的替代路线（供后续优化避坑）

| 替代路线 | 理论诉求 | 结合归因报告的否决依据 |
| --- | --- | --- |
| **将像素状态 `(R,G,B,D,T)` 存入 Shared Memory** | 解耦 \(W_R\) 与 tile 大小；支持 CTA 内动态领块消木桶 | ① 并发融合下 SMEM 不可与 Deform 复用，FP32 像素状态需 `20 B/px`（`16×16` 为 `5 KB`，`32×16` 为 `10 KB`，`32×32` 为 `20 KB`），SMEM 反涨并挤压 L1 命中率，威胁 `4 CTAs/SM`；② 每批每活跃子块固定引入 `10` 条 SMEM R/W（`40 B/线程`），直接撞击 `fused_wide` 的 #1 Stall `short_scoreboard (4.35)` 与 `94.89%` L1/TEX；③ 实测 CTA 重叠率已达 `72.1%`，木桶空等非主瓶颈。 |
| **专职 Producer Loader Warp + 双缓冲（现阶段）** | 显式重叠两跳 gather 与 blending | ① 无 warpgroup 级 `setmaxnreg` 时，专职 Loader 仍按全 CTA 最高寄存器分配，白占 `1–2` 个 warp 槽位与寄存器；② 单 warp 两跳间接寻址（`ids -> attrs`）并发内存请求不足；③ 需双向 `mbarrier` 握手传递 early-exit 状态，同步复杂度与死锁风险高。 |
| **直接上 `32×32`（`2×2`）共享 sorted list** | 跨 4 tile 共享高斯全局加载 | ① 寄存器常驻约束 \(P = N_{\text{pix}} / (32 \cdot W_R)\) 下，`8 warps` 需 \(P = 4\)（仅像素累加器即占 `20 regs`，撞穿 `384 threads` 的 `40 regs` 红线），`4 warps` 需 \(P = 8\)（`40 regs`，不可行）；② `wide` 下 Raster Global Load Sectors 仅 `8.61M`，只占融合总量 `153.20M` 的 **`5.6%`**，现阶段跨 tile 去重的绝对收益远小于寄存器与小高斯列表膨胀（\(4/\bar{k}\) 倍）风险。 |

---

## 3. 两种目标形态的技术方案

### 3.1 共性机制：小 Batch（`32`）+ 协同加载 + `__ballot_sync` 保守椭圆裁剪

1. **Batch 与 SMEM 布局**：
   - 将单批高斯数 `kRasterBatchSize` 从 `256` 降至 **`32`**，复用 `wide` 的 `40 B/Gaussian` 布局（`xy: float2`、`conic_opacity: float4`、`rgbd: float4`）。
   - `RasterScratch` 从 `10,240 B` 降至 **`1,280 B`**（`-87.5%`）；若需在 SMEM 缓存 `32` 个 `int` 索引或小型归约槽，总计仍控制在 **`<= 1,536 B`**。
   - **单缓冲 + 单 Barrier**：沿用现有 `raster_sync`（`bar.sync 1`）与 `raster_done_count`（`bar.red.popc.u32 ..., 1`），**不新增任何硬件 barrier ID**，确保全 CTA 总 barriers 维持在 `3`。
2. **多 Warp 属性级协同加载（防止加载并行度塌缩）**：
   - 避免仅由 `warp 0` 独自加载 32 个高斯的全部属性。利用 `128`（4 warps）或 `256`（8 warps）线程并行分摊属性加载：
     - 32 个 `ids[batch_begin + 0..31]` 仅占 `128 B`（单条缓存行），各加载 warp 读取 `g = p.ids[batch_begin + lane]` 可直接在 L1 广播命中；
     - `warp 0` 加载 `p.means[g] -> s.xy[lane]`；
     - `warp 1` 加载 `p.conics[g]` 与 `p.opacities[g] -> s.conic_opacity[lane]`；
     - `warp 2` 加载 `p.colors + g*4`（对齐时走 `float4`）`-> s.rgbd[lane]`；
     - 其余 warp 无需等待额外串行阶段，单次 `raster_sync` 后即进入裁剪与混合。
3. **单拍并行 Warp Mask 生成（保持 Bit-Exact）**：
   - 利用 `batch = 32` 与 warp 宽度 `32` 的 1:1 匹配：第 `lane` 号线程测试第 `lane` 个高斯是否可能对本 warp 覆盖的像素矩形 \([x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]\) 产生有效贡献（\(\alpha \ge 1/255\)），随后执行一条 `__ballot_sync(0xffffffff, hit)` 得到 `uint32_t mask`。
   - **保守判定原则（Bit-Exact 硬前提）**：
     - 对高斯二次型 \(\sigma(x, y) = \frac{1}{2}(a \Delta x^2 + c \Delta y^2) + b \Delta x \Delta y\)，计算矩形框内 \(\sigma\) 的保守下界 \(\sigma_{\min}\)（或将椭圆解析外接 AABB 扩大安全裕度 \(\epsilon\) 与矩形框求交），并对比阈值 \(\tau = \ln(255 \cdot \text{opacity})\)（含浮点保守裕度）。
     - **宁可保留极少数边缘假阳性，绝不误剪任何实际满足 `sigma >= 0 && alpha >= 1/255` 的高斯**；内循环仍保留原始逐像素判断与 `while (mask) { int t = __ffs(mask) - 1; mask &= mask - 1; ... }` 严格前到后顺序，以保证输出与基线 bit-exact 一致。

### 3.2 形态 1：`16×16` + 8 Raster Warps（`P = 1`，`384 threads`）

- **Warp / 像素映射**：将 `16×16` tile 切分为 `2 × 4 = 8` 个紧凑 **`8×4`** 子块（每 warp 1 块，`lane % 8` 为块内列，`lane / 8` 为块内行），取代原有的 `16×2` 行条映射（周长更短、裁剪率更高）。
- **状态驻留**：每线程仅维护 `1` 个像素状态（`5` 个 FP32 累加器 + `last` + `done`），`row`/`col`/`inside` 不必在主循环中常驻寄存器（可由 `tile` 与 `tid` 在写回阶段重算，或压缩为紧凑局部量），严格守住 `40 regs/thread`。
- **定位**：**风险最低、最直接验证“降 SMEM + 砍 `34.80M` SMEM Load Wavefronts”净收益的基准形态**。

### 3.3 形态 2：`16×16` + 4 Raster Warps（`P = 2`，`256 threads`）

- **Warp / 像素映射（提供两种子变体供消融）**：
  - **子变体 2A（紧凑 `8×8` + 双像素增量 ILP）**：将 `16×16` 切为 `2 × 2 = 4` 个 **`8×8`** 正方形块，每 warp 独占 1 块；线程排布 `8×4`，每线程负责竖向相邻的 `1×2` 两像素 `(x, 2y)` 与 `(x, 2y+1)`。每 batch 仅需 1 条 `__ballot_sync`，每个命中高斯从 SMEM 只读 1 次，且第二像素二次型通过增量步进更新（减少 FMA 次数）。
  - **子变体 2B（分离双 `8×4` + 独立双 Mask 与独立 Early-Exit）**：每 warp 覆盖两块 `8×4`（Region A / B），线程 `lane` 的 Pixel 0 对应块 A、Pixel 1 对应块 B；每 batch 发 2 条 `__ballot_sync` 得到 `maskA` / `maskB`，若块 A 全饱和（`doneA`）直接置 `maskA = 0` 跳过，裁剪粒度保持 `8×4`。
- **寄存器优势与战略价值**：
  - 依据归因报告表 5.1，`256 threads`（`4+4` warps）在 `4 CTAs/SM` 下的寄存器上限高达 **`64 regs/thread`**，有充足空间容纳 `P = 2`（`10 regs` 像素状态）且实现 **零 Register Spill**。
  - 同时，4-warp 高效 Raster 外壳是后续解锁 `d8`（修复 `16 barriers` 后组装 **`4 Raster + 8 Deform = 384 threads`**）的前置基石。

### 3.4 核心执行伪代码骨架

```text
// Raster subgroup (RasterThreads = 256 for Form 1, 128 for Form 2)
compute_warp_region_boxes(tile, warp_id) -> warp_box(es)
init_pixel_accumulators_in_registers(P = 1 or 2)

for batch_begin in range(tile_begin, tile_end, step=32):
    if raster_done_count(all_local_pixels_done) == RasterThreads:
        break
    size = min(32, tile_end - batch_begin)

    // 1. Cooperative attribute-split load into ~1.28 KB SMEM
    coop_load_batch32(smem, p, batch_begin, size)
    raster_sync()

    // 2. Single-step conservative ellipse-box test & 32-bit ballot mask
    for each region r owned by this warp (1 for Form 1/2A, 2 for Form 2B):
        if warp_region_done[r]:
            mask[r] = 0
        else:
            hit = (lane < size) && conservative_ellipse_box_hit(smem[lane], warp_box[r])
            mask[r] = __ballot_sync(0xffffffff, hit)

    // 3. Exact ordered blending over set bits only
    for each region r:
        while mask[r] != 0:
            t = __ffs(mask[r]) - 1
            mask[r] &= (mask[r] - 1)
            blend_pixels_in_region(r, smem[t], ...)  // identical math & early-exit check

    // 4. Protect single-buffered SMEM before next batch overwrite
    raster_sync()
```

---

## 4. 收益、风险与缓解措施汇总

### 4.1 预期收益

| 收益维度 | 量化预期（对比 `tensor_v7_ca_wide` 基线） | 作用机理 |
| --- | --- | --- |
| **Static SMEM 占用** | Raster SMEM：`10,240 B → ~1,280–1,536 B`（**`-85% ~ -87.5%`**）；融合总 SMEM：`25,196 B → ~16.5 KB`；`4 CTAs/SM` 每 SM 释放 **`~35 KB`** | 缩小 `batch` 至 32，将释放的片上 SRAM 归还 Unified L1 Cache |
| **L1 命中率回升** | 缓解融合态 L1 Hit Rate 下跌（当前 `75.29%` vs `solo_d 83.91%`），降低 `+30.2%` L2 额外流量 | 每 SM 多出 `~35 KB` L1 容量，间接惠及 Deform 权重与 Raster gather |
| **SMEM 读流量与 #1 Stall** | 显著削减 `solo_r_wide` 的 **`34.80M` SMEM Load Wavefronts**，压低 `fused_wide` 的 #1 Stall `short_scoreboard (4.35)` | `8×4` / `8×8` warp 裁剪跳过大量未命中高斯，省去内循环 SMEM 读取与二次型计算 |
| **端到端融合耗时（单做 Raster）** | `fused_wide` 预期从 `6.83 ms` 降至 **`~5.9–6.2 ms`**（受限于 Deform 占 `76.4%` L1/TEX） | 压缩 Raster 占用的 `1.49 ms-eq` L1/TEX + 降低对 Deform 的 L1 挤压 |
| **架构延展性（形态 2）** | 为后续修复 `d8` `16 barriers` 后的 `4R + 8D` 融合配比提供现成高效 4-warp Raster 底座 | 避免未来扩展 Deform 时因 Raster 占 8 warp 导致 CTA 涨至 `512 threads` |

### 4.2 核心风险与缓解策略

| 风险项 | 触发机理 | 严重度 | 缓解与观测手段 |
| --- | --- | --- | --- |
| **1. 同步频率放大 `8×`** | `batch` 从 256 降至 32，`raster_sync` 与 `raster_done_count` 次数增至 8 倍，可能推高 `barrier` stall | 中 | 单批循环内保持极简同步（合并尾部 `bar.sync` 与下轮 `bar.red.popc` 时需谨慎防数据竞争，优先测标准 2 次同步并用 `ncu` 对比 `barrier` stall；若 `barrier` 成为新热点，可对照测试 `batch = 64` 双 `uint32_t` mask） |
| **2. 单缓冲下 Warp 间木桶效应** | 单缓冲要求所有 Raster warp 在 `raster_sync` 对齐后覆写 SMEM，每批耗时由 \(\max_w \text{popc}(\text{mask}_w)\) 而非均值决定 | 中 | 保持 `16×16` 内紧凑 `8×4` / `8×8` 形状（局部密度方差远小于 `32×32`）；通过独立 `solo_r` profile 核验实际跳过率与 `max/mean` 收益 |
| **3. 形态 1 触碰 `40 regs` 红线引发 Spill** | `384 threads` × `4 CTAs/SM` 硬顶 `40 regs/thread`，`tensor_v7_ca_wide` 已踩满 `40 regs`（含 `24 B/48 B` spill）；椭圆判定若多占临时寄存器会加剧 Spill | **高** | 将 `row`/`col`/`inside` 移出长生命周期结构体；保持椭圆判定逻辑精简（优先用紧凑 AABB 粗判或轻量解析式）；每次编译必须用 `ptxas -v` 检查 `Spill St/Ld` 与 `ncu` 的 Local Mem Sectors |
| **4. 椭圆裁剪误剪破坏 Bit-Exact** | 浮点舍入或非保守包围盒估算可能误跳过边缘有效高斯，导致 `rgb_diff > 0` | 高 | 判定式必须按数学保守下界并加安全裕度 \(\epsilon\)；每次修改必跑 5 帧全量 `bench.py` 校验 `rgb_diff == 0.00e+00` |
| **5. 形态 2 单算子吞吐落后于 `r8`** | `4 warps` 相对 `8 warps` 活跃 Raster warp 减半（`16 vs 32 warps/SM`），在重 tile 尾延迟或访存隐藏上可能略弱 | 中 | 对比子变体 2A（双像素 ILP 省 FMA）与 2B（细粒度 `8×4` + 独立 early-exit），以 `fused` 耗时与 `solo_r` 耗时综合评估 |

---

## 5. 硬性硬件资源约束（Thor `sm_110`）

任何形态 1 / 形态 2 的实现与调优，在提交或合入新基线前必须满足以下硬约束（测试基准：`inputs/flame_steak_cam00_5f.pt`，`sm_110`）：

| 资源 / 契约维度 | 形态 1（`384 threads`, `8R+4D`）约束 | 形态 2（`256 threads`, `4R+4D`）约束 | 核验方式 |
| --- | --- | --- | --- |
| **Active CTAs / SM** | **必须 `== 4`**（严禁跌至 `<= 3`） | **必须 `== 4`**（严禁跌至 `<= 3`） | `ext.resources()` |
| **Registers / Thread** | **`<= 40`**（由 `384 × 40 × 4 <= 65,536` 锁定） | **`<= 64`**（由 `256 × 64 × 4 <= 65,536` 锁定） | `ptxas -v` / `ext.resources()` |
| **Register Spill / Local Mem** | Local Mem Sectors 不得超过基线 `1.56M`（目标向 `0` 收敛） | **目标 `0 / 0` spill** | `ptxas -v` + `ncu` |
| **Raster Static SMEM** | **`<= 2,048 B`**（融合总静态 SMEM **`<= 17,000 B`**） | **`<= 2,048 B`**（融合总静态 SMEM **`<= 17,000 B`**） | `ptxas -v` / `ext.resources()` |
| **Hardware Barriers** | 全 CTA **`<= 3`**（Raster 仅复用 `bar 1`，严禁触碰 `16`） | 全 CTA **`<= 3`**（同左） | `ptxas -v` |
| **数值一致性** | 全部 5 帧 `rgb_diff = 0.00e+00`、`mlp_diff = 0.00e+00` | 全部 5 帧 `rgb_diff = 0.00e+00`、`mlp_diff = 0.00e+00` | `bench.py` |
| **工程边界** | 仅修改 `gsplat-ca-bench` 内代码；执行 GPU 任务前 `nvidia-smi` 确认空闲 | 同左 | `git status` + `nvidia-smi` |

---

## 6. 升级至更大 Tile Group（`32×16` / `32×32`）的量化准入门槛

完成形态 1 与形态 2 的实测与 `ncu` profile 后，**仅当同时满足以下条件时**，才启动跨 tile 共享 sorted list（`32×16` 优先于 `32×32`）的扩展探索：

1. **数据侧重合率达标（零代码前置统计）**：对 `inputs/flame_steak_cam00_5f.pt` 离线统计相邻 `2×1`（或 `2×2`）tile 的 `ids` 去重率与平均覆盖子块数 \(\bar{k}\)：
   - 对 `2×1`（`32×16`）：建议 \(\bar{k} \ge 1.45\)（全局 `ids` 去重率 \(\ge 31\%\)，列表膨胀倍率 \(2/\bar{k} \le 1.38\times\)）；
   - 对 `2×2`（`32×32`）：建议 \(\bar{k} \ge 2.0\)（全局 `ids` 去重率 \(\ge 50\%\)，列表膨胀倍率 \(4/\bar{k} \le 2.0\times\)）。
2. **瓶颈占比达标（来自 `ncu`）**：
   - Raster 的 Global Load Sectors（当前 `wide` 仅 `8.61M`）在全融合核访存中的占比显著提升（通常需在 **Deform 侧 P0 权重复用落地、大幅压低 Deform `144.54M` Global Load 之后**），跨 tile 削减 Global Load 才能转化为可观的端到端收益。
3. **资源预算可控**：
   - 必须保证像素状态仍驻留寄存器（满足 \(P = N_{\text{pix}} / (32 \cdot W_R) \le 2\)，或在不破坏 `Active CTAs/SM` 且无明显 Local Mem Spill 的前提下验证 `P = 4`），不回退到“像素状态存 SMEM”的高 LSU 税路径。
   - 若 `raster_tiles` 缩减（如 `5,440 → 2,720` 或 `1,360`）导致与 `deform_tiles = 6,971` 的比例偏离 `1:1–1:2`，需同步重构 `candidate_aware` / 多 Deform tile 配对逻辑。

---

## 7. 建议实施与验证步骤（待确认后执行）

1. **离线可行性摸底（无代码改动，可选并行）**：统计 `inputs/flame_steak_cam00_5f.pt` 的高斯尺寸分布、`8×4` / `8×8` 理论裁剪跳过率，以及 `2×1` / `2×2` 跨 tile `ids` 重合度 \(\bar{k}\)，提前建立理论基线。
2. **实现并验证形态 1（`wide_b32_mask_r8`）**：
   - 在 `loader.py` 中新增独立编译变体（不破坏现有 `tensor_v7_ca_wide` 基线）；
   - 核验 `ptxas -v`（regs / smem / barriers / spill）与 5 帧 `bench.py`（`warmup=10, iters=50`，确认 `0.00e+00` bit-exact）；
   - 采集 `solo_r` 与 `fused` 的 `ncu` 指标，重点核对 `L1/TEX Throughput`、`L1 Hit Rate`、`SMEM Load Wavefronts`、`short_scoreboard` 与 `barrier` stall 变化。
3. **实现并验证形态 2（`wide_b32_mask_r4`，对比 2A 与 2B）**：
   - 同口径验证 `ptxas -v`、`bench.py` 与 `ncu`；若 `batch = 32` 出现明显 `barrier` stall，增加 `batch = 64` 对照组。
4. **Profile 复盘与下一跳决策**：
   - 将实测结果沉淀至 `.agents/docs/` 并更新 `.agents/index.md`；
   - 根据实测数据决定：直接切入 **Deform 侧 P0（权重复用 + Bank Conflict 修复）** 与 **P2（解锁 `d8` `16 barriers`）**，还是按第 6 节门槛继续推进 `32×16` Tile Group。
