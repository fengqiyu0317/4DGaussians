# 独立算子优化与重新融合实施方案 Spec

- **状态**：已确认（待执行）
- **适用仓库**：`gsplat-ca-bench`（目标设备 `thor`：`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 `tensor_v7_ca` / `tensor_v7_ca_wide` 基线）
- **关联文档**：
  - [项目概览、脚本实现与运行方式](../docs/overview-and-usage.md)
  - [内核变体与超参说明](../docs/kernel-parameters.md)
  - [Thor 基线实验结果](../docs/thor-baseline-results.md)
  - [Thor 融合 Kernel 性能瓶颈定量归因报告](../docs/thor-fused-bottleneck-attribution.md)
  - [Raster 小 Batch 与 Warp 级裁剪优化设计参考](../docs/raster-small-batch-warp-culling-design.md)
  - [Deform MLP 数据流优化设计参考（方案 3 与方案 4）](../docs/fused-kernel-deform-dataflow-options.md)

---

## 1. 背景与动机

依据 [Thor 融合 Kernel 性能瓶颈定量归因报告](../docs/thor-fused-bottleneck-attribution.md)（测试条件：NVIDIA Thor `sm_110`，20 SMs，CUDA `13.0`，Driver `580.00`，未锁频；输入 `inputs/flame_steak_cam00_5f.pt`，\(N = 111{,}525\)，分辨率 `1352×1014`，`warmup=10, iters=50`）：

1. **融合主瓶颈已钉死在 SM 内部 `L1/TEX + LSU/SMEM` 争用（占性能缺口 ~67%–73%）**：
   - 默认基线 `tensor_v7_ca` 融合耗时 `8.301 ms`（vs solo 之和 `8.808 ms`，`1.061×`）；最优既有变体 `tensor_v7_ca_wide`（`8R+4D`，`384 threads`，`25.2 KB` SMEM，`4 CTAs/SM`）融合耗时 `6.833 ms`（vs solo 之和 `7.977 ms`，`1.167×`）。
   - 按 L1/TEX 吞吐守恒估算，当前 `fused_wide` 中 **Deform 占 `76.4%`**（`solo_d = 4.90 ms`，`98.47%` L1/TEX，`144.54M` Global Load Sectors，`2.68M` SMEM Store Bank Conflicts，Tensor Core 利用率仅 `7.76%`），**Raster 占 `23.6%`**（`solo_r_wide = 3.08 ms`，`48.50%` L1/TEX，`34.80M` SMEM Load Wavefronts，`10.24 KB` SMEM）。
2. **需要兼顾开发速度与最终融合性能的工程路径**：
   - 直接在融合核内同时改写双侧数据流耦合度高、归因困难；但若独立优化 solo kernel 时不考虑融合约束，后续重新 fuse 容易遭遇 Occupancy 悬崖（如 `4 CTAs/SM → 1–2 CTAs/SM`）与代码重写。
   - 同时，Deform 扩大行块至 \(M \in \{32, 64\}\) 后，`deform_tiles`（`3,486` / `1,743`）会小于 `raster_tiles`（`5,440`），反转了既有静态 `1:1–1:2` 配对的前提，需要在重新 fuse 时平滑衔接静态配对与 Persistent 动态调度。

本 Spec 定义一套 **Fusion-Ready 契约驱动的“先 Deform solo → 后 Raster solo → 重新 fuse 与联合调优”实施方案**，在保持模块清晰、接口可读的前提下，系统性释放 L1/TEX 与 SMEM 瓶颈。

---

## 2. 目标、非目标与已确认边界

### 2.1 目标（已确认）
- **Fusion-Ready 契约**：两个 solo kernel 从一开始即以可复用 `__device__` 设备函数形态开发，使用显式命名 barrier（禁用 `__syncthreads()`）与独立 `Scratch` 结构体，并监控融合态 SMEM / 寄存器 / Barrier 预算。
- **推进节奏与调参纪律**：按 **先 Deform solo → 后 Raster solo → 重新 fuse 联合调参** 顺序推进；solo 阶段仅实现核心算法逻辑并保留影响资源配置的编译期/模板参数接口，**不**在单算子阶段做耗时参数搜索，把资源配比调优留到 fuse 阶段。
- **Deform 多精度保留与质量/性能评估**：在 Deform solo 阶段保留不同精度的算子变体（FP32 Backbone / FP16 WMMA Backbone / 可选 BF16 WMMA Backbone），系统测试不同精度与行块参数 \(M \in \{16, 32, 64\}\) 下的延迟、硬件指标与数值质量（含分头误差）。
- **代码模块化与可读性**：保持代码接口清晰，按职责拆分为多个独立文件，不将新逻辑堆砌进既有单体 `.cu`/`.cuh` 文件。
- **双调度开关重新 Fuse**：重新 fuse 时同时保留**静态配对**（用于快速跑通与单变量 A/B）与 **Persistent + 双独立 `atomicAdd` 游标**（用于解耦 tile 比例反转与消除木桶空等）两种编译开关并同台对比。

### 2.2 非目标（本轮不做）
- **不修改**现有基线文件 `csrc/mixed_tensor_v7_ca.cu`、`csrc/bindings_tensor_v7_ca.cpp`、`csrc/include/deform_mlp_device.cuh`，确保随时可与 `tensor_v7_ca` / `tensor_v7_ca_wide` 做对照与回滚。
- **不修改** `inputs/*.pt` 快照契约、`../4DGaussians` 仓库及 `/data/gsplat-wide-thor-20261103/assets/` 只读资产。
- 本轮聚焦 `d4`（单 Deform 组，天然 \(\le 3\) barriers），**暂不修复** `d8`（`GSPLAT_MIXED_DEFORM_GROUPS=2`）的 `16 barriers` 问题。
- 本轮**暂不实现** Deform 方案 4（per-CTA L2 workspace）、Raster 形态 2B（双 `8×4` 双 mask）及 `32×16` / `32×32` 跨 tile 共享 list；仅在重新 fuse 实测后依据 `ncu` 数据决定是否立项扩展。

---

## 3. 执行环境、资源依赖与约束

- **目标设备**：`thor`（NVIDIA Thor，`aarch64`，`sm_110`，20 SMs，CUDA `13.0`，Driver `580.00`，未锁频）。
- **项目根路径**：`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`。
- **运行环境**：`source env.sh`（复用 `../4DGaussians/.venv`，Python `3.10.22`，PyTorch `2.12.0+cu130`）。
- **基准输入快照**：`inputs/flame_steak_cam00_5f.pt`（`cam00` 5 帧，\(N = 111{,}525\)，`1352×1014`，`5,440` 个 16×16 Raster tile）。
- **运行前约束**：执行 GPU benchmark 或 `ncu` 前需经 `nvidia-smi` 确认无其他高负载计算进程；所有量化结论须附带设备、变体名、参数组合及未锁频条件。

---

## 4. 架构契约与模块化文件布局

### 4.1 Fusion-Ready 设备函数契约（已确认）

1. **显式命名 Barrier 隔离**：
   - 严禁在可复用 `__device__` 核心函数中调用 `__syncthreads()`。
   - Raster subgroup 固定使用 `bar 1`（`bar.sync 1` 与 `bar.red.popc.u32 ..., 1`）；Deform subgroup 固定使用 `bar 2`（`bar.sync 2`，4 warps = 128 threads）；融合外壳全 CTA 硬件 barrier 总数严格控制在 **`<= 3`**。
2. **独立 `Scratch` 与状态接口**：
   - Deform 与 Raster 各自封装独立的 `struct DeformScratchV8<M, Precision>` 与 `struct RasterScratchB32<BatchSize>`；solo 核各自实例化一份，fused 核并排声明两份，无隐式共享变量或硬编码 SMEM 偏移。
3. **单 Tile 执行粒度**：
   - 设备函数接口按“处理单个 tile/chunk”设计：`deform_tile_device<...>(params, scratch, tile_idx, lane_in_group)` 与 `raster_tile_device<...>(params, scratch, tile_idx, tid_in_group)`；
   - Solo 核、静态配对融合核与 Persistent 融合核仅在最外层决定如何获取 `tile_idx`（`blockIdx.x` 映射或 `atomicAdd` 游标），核心计算逻辑 100% 复用。

### 4.2 多文件代码组织（已确认原则 + 推荐布局）

为保证接口清晰与长期可读性，新实现按职责拆分为独立文件（与既有 v7 基线完全隔离）：

| 文件路径（相对 `gsplat-ca-bench/`） | 职责与边界 |
| --- | --- |
| `csrc/include/fusion_contract.cuh` | 公共常量、命名 barrier ID 定义（`kRasterBarId=1`, `kDeformBarId=2`）、subgroup 同步原语（`subgroup_sync<BarId, Threads>()`、`subgroup_popc<BarId, Threads>(pred)`） |
| `csrc/include/deform_mlp_v8_device.cuh` | Deform 方案 3 设备实现：精度策略 trait（`FP32` / `FP16` / `BF16` Backbone）、无 bank conflict 的 SMEM 布局、`features`/`hidden` union、`M ∈ {16, 32, 64}` 外层 head / 内层 16-row micro-tile 复用循环 |
| `csrc/include/raster_b32_device.cuh` | Raster 小 Batch 设备实现：模板参数 `<RasterWarps, BatchSize>`、多 warp 协同属性拆分加载、`__ballot_sync` 保守椭圆裁剪、`r8 (8×4, P=1)` 与 `r4 (8×8, P=2)` 像素映射及严格前到后混合 |
| `csrc/fused_v8_kernels.cu` | 薄封装 `__global__` 入口：`solo_deform_v8`、`solo_raster_v8`、`fused_v8_static`、`fused_v8_persistent`，以及 launcher 侧权重精度转换（如 FP32 → FP16/BF16，避免改动 `.pt` 输入） |
| `csrc/bindings_v8.cpp` | 独立 PyBind11 绑定：暴露 `forward`、`raster_forward`、`mlp_forward`、`resources`、`standalone_resources`，保持与 `bench.py` 调用签名一致 |
| `loader.py` | 新增 v8 变体注册表与编译宏映射（保留原有 `VARIANTS` 不变），支持通过清晰命名或结构化配置组合编译不同精度与资源参数 |
| `bench.py` | 扩展基线对照校验与多精度分头误差统计，保留原命令行向后兼容 |

### 4.3 编译期资源配置旋钮与融合态预算

| 参数旋钮 | 取值范围 | 作用与影响资源 |
| --- | --- | --- |
| `kDeformTileRows` (\(M\)) | `16` / `32` / `64` | 控制 `s.activated` SMEM 大小与 Head 权重复用倍率（1× / 2× / 4×） |
| `kDeformBackbonePrec` | `FP32` / `FP16` / `BF16` | 控制 Backbone 计算精度、权重大小（`16 KB` vs `8 KB`）与执行单元（CUDA Core vs WMMA Tensor Core） |
| `kDeformReuseWeights` | `0` / `1` | 仅在 `FP32` Backbone 下生效，控制 Backbone 权重复用消融 |
| `kRasterWarps` | `8` / `4` | `8` = 形态 1（`8×4`, \(P=1\), 红线 `<= 40 regs`）；`4` = 形态 2A（`8×8`, \(P=2\), 红线 `<= 64 regs`） |
| `kRasterBatchSize` | `32` / `64` | 控制 `RasterScratch` 大小（`~1.3 KB` vs `~2.6 KB`）与 `bar 1` 同步频率 |
| `kFusedSchedMode` | `0`（Static） / `1`（Persistent） | 控制融合外壳采用静态重 tile 配对还是 Persistent 双独立 `atomicAdd` 游标 |
| `kMinBlocks` | `4`（默认） / `3` | `__launch_bounds__` 目标常驻 CTA 数（融合态优先守住 `4 CTAs/SM`） |

**融合态静态 SMEM 预算参考（`d4` 单 Deform 组，含 `features`/`hidden` union）**：

| 组合 | Raster SMEM | Deform SMEM | 融合总 SMEM / CTA | `4 CTAs/SM` 合计 | 对比 `tensor_v7_ca_wide`（`25.2 KB`） |
| --- | :---: | :---: | :---: | :---: | --- |
| `batch=32` + `M=32` | ~1.3 KB | ~17.2 KB | **~18.5 KB** | ~74 KB | **减少 ~6.7 KB/CTA（每 SM 释放 ~27 KB L1）** |
| `batch=32` + `M=64` | ~1.3 KB | ~25.9 KB | **~27.2 KB** | ~109 KB | 基本持平（权重流量再降 2×） |
| `batch=64` + `M=32` | ~2.6 KB | ~17.2 KB | **~19.8 KB** | ~79 KB | 减少 ~5.4 KB/CTA |

---

## 5. 分阶段执行步骤

### 阶段 0：评测脚本基线对照与质量指标增强

- **目标**：在不改变既有默认行为的前提下，让 `bench.py` 支持对比任意新变体与原始 `tensor_v7_ca` 基线的数值质量。
- **改动范围**：`bench.py`（可选 `--ref-variant tensor_v7_ca` 参数）。
- **新增指标**：
  - 同变体一致性（原有）：`rgb_max_abs_diff`、`mlp_max_abs_diff`（要求均为 `0.00e+00`）；
  - 相对基线质量（新增）：`ref_rgb_max_abs_diff`、Deform 总体与 5 个输出头（`d_xyz[3]`、`d_scale[3]`、`d_rot[4]`、`d_opacity[1]`、`d_sh[48]`）各自的 `max_abs_diff`、`mean_abs_diff`、`rmse`；
  - 资源摘要：在结果 JSON 中记录 `resources()` 与 `standalone_resources()`。
- **阶段验收**：对 `tensor_v7_ca_wide --ref-variant tensor_v7_ca` 跑 5 帧，所有误差为 `0.00e+00`，计时无异常波动。

### 阶段 1：Deform Solo 实现与多精度 / 参数评测

- **目标**：在 `csrc/include/fusion_contract.cuh` + `csrc/include/deform_mlp_v8_device.cuh` + `csrc/fused_v8_kernels.cu` + `csrc/bindings_v8.cpp` 中完成 Deform 方案 3 与多精度算子，验证性能与数值质量。
- **核心实现子步**：
  1. **消除 SMEM Store Bank Conflicts**：定位并重构原有 `deform_mlp_device.cuh` 中产生 `2.68M` SMEM Store Bank Conflicts 的写入布局（通过行 stride padding / swizzle 消除冲突），确保新布局下冲突趋近于 `0`。
  2. **实现方案 3 大行块与 SMEM 复用（\(M \in \{16, 32, 64\}\)）**：
     - `s.features` 与 `s.hidden` 采用 `union` 复用；
     - `s.activated` 按 \(M \times 136\)（FP16，含 8-half padding）分配；
     - 阶段 A 连续算完 `M/16` 个 micro-tile 的 Backbone + ReLU 写入 `s.activated`；阶段 B 外层遍历 `head = 0..4`、内层连续扫 `M/16` 个 micro-tile 复用单 head 权重，`s.hidden` 保持 16 行复用。
  3. **保留并实现多精度 Backbone 算子（通过精度 trait 分离，避免深层 `#ifdef` 嵌套）**：
     - **`FP32` Backbone**（支持 `ReuseWeights=0/1`）：保持原始 FP32 算术，作为无损/近无损精度基准；
     - **`FP16` WMMA Backbone**：launcher 侧将 `[32, 128]` FP32 权重转为 FP16（`8 KB`，缓存或按调用轻量转换，不改动 `.pt` 输入）；device 侧将 `[16, 32]` FP32 特征转 FP16 载入 SMEM，走 `wmma::mma_sync`（FP16 输入、FP32 累加）输出 FP16 `s.activated`；
     - **`BF16` WMMA Backbone**（实现建议，若 `sm_110` WMMA 编译无阻塞则同步接入）：同构于 `FP16` trait，使用 `__nv_bfloat16` 对比动态范围与分头误差。
- **阶段评测（性能 × 质量矩阵，不做细粒度微调）**：
  - 矩阵范围：精度（`FP32` / `FP16` / `BF16`）× 行块（\(M \in \{16, 32, 64\}\)）；
  - 每项记录：`ptxas -v`（regs / smem / barriers / spill）、5 帧 `solo_mlp` 中位数耗时、相对 `tensor_v7_ca` 基线的总体与 5 个 head 的 `max_abs_diff` / `mean_abs_diff` / `rmse`；
  - **里程碑 `ncu`**：挑选 1–2 个代表变体（如 `M=32, FP32` 与 `M=32, FP16`）采集 `ncu`，核验 Global Load Sectors（目标远低于 `144.5M`）、L1/TEX 吞吐（目标大幅脱离 `98.5%`）、SMEM Store Bank Conflicts（目标趋近 `0`）与 Tensor Core 利用率。

### 阶段 2：Raster Solo 实现（模板化小 Batch + 保守椭圆裁剪）

- **目标**：在 `csrc/include/raster_b32_device.cuh` 中实现模板化 `gsplat_raster_b32_device<RasterWarps, BatchSize>`，挂入 `fused_v8_kernels.cu` 的 `solo_raster_v8`。
- **核心实现子步**：
  1. **多 Warp 属性级协同加载**：`RasterScratchB32<BatchSize>` 仅存当前 batch（`batch=32` 约 `1.28 KB`，`batch=64` 约 `2.56 KB`）；由 `warp 0/1/2` 分别并行加载 `xy`、`conic_opacity`、`rgbd`，单次 `bar 1` 同步后进入裁剪。
  2. **双形态模板化像素映射**：
     - `RasterWarps = 8`（形态 1，`384` 融合线程）：将 `16×16` 划分为 `2×4` 个紧凑 `8×4` 子块（\(P=1\)），移出长生命周期 `row/col/inside` 字段以严守 `<= 40 regs/thread`；
     - `RasterWarps = 4`（形态 2A，`256` 融合线程）：将 `16×16` 划分为 `2×2` 个紧凑 `8×8` 正方形块，每线程负责竖向相邻 `1×2` 两像素（\(P=2\)），二次型采用增量步进减少 FMA，利用 `<= 64 regs/thread` 裕度目标零 spill。
  3. **单拍 `__ballot_sync` 保守椭圆裁剪**：
     - 对高斯二次型计算 warp 覆盖矩形内的保守下界（含浮点安全裕度 \(\epsilon\)），与 \(\tau = \ln(255 \cdot \text{opacity})\) 比较；
     - `batch=32` 生成 1 个 `uint32_t mask`，`batch=64` 生成 2 个 `uint32_t mask`；内循环按 `__ffs(mask) - 1` 严格前到后顺序执行原始精确判断与混合。
- **阶段评测（验证逻辑与资源，不做细粒度微调）**：
  - 验证组合：`r8` / `r4` × `batch=32`（必要时抽测 `batch=64`）；
  - 核验 `ptxas -v`（regs / smem / barriers / spill）与 5 帧 `bench.py`：**相对基线严格 `ref_rgb_max_abs_diff == 0.00e+00`**；
  - **里程碑 `ncu`**：对 `r8, batch=32` 与 `r4, batch=32` 采集 `ncu`，核验 SMEM Load Wavefronts（对比基线 `34.80M`）与 `barrier` stall 是否成为新热点。

### 阶段 3：重新 Fuse 与联合资源调优

- **Step 3A — 静态配对融合外壳（快速闭环 + 单变量 A/B）**：
  - 将阶段 1 的 `deform_tile_device` 与阶段 2 的 `raster_tile_device` 接入 `fused_v8_static`；
  - 处理 `deform_tiles < raster_tiles`（\(M=32/64\)）的映射逻辑：按 `candidate_aware` 将 `deform_tiles` 优先分配给候选高斯数最多的重 Raster CTA（保持 `gridDim.x = raster_tiles`）；
  - 5 帧验证 `fused vs solo` 双 `0.00e+00`，记录首版新融合耗时，与 `6.833 ms` 基线做单变量对比。
- **Step 3B — Persistent + 双独立 `atomicAdd` 游标外壳**：
  - 实现 `fused_v8_persistent`：`gridDim.x = P`（常驻 CTA 数，如 `20 SMs × 4 CTAs/SM = 80`），Raster subgroup 与 Deform subgroup 各自通过独立的设备端 `atomicAdd` 游标领取 tile，完全解耦 `raster_tiles` 与 `deform_tiles` 的数量比例与长尾负载；
  - 游标清零内置于 launcher（保证单次调用自洽且兼容后续 CUDA Graph）；
  - 同配置下与 Step 3A 做头对头对比。
- **Step 3C — 融合态联合资源配置网格调优**：
  - 在融合态下系统评测核心参数组合：
    - Warp 配比：`8R+4D` vs `4R+4D`；
    - Deform 行块与精度：\(M \in \{32, 64\}\) × 阶段 1 胜出的精度档位（如 `FP32` vs `FP16`/`BF16`）；
    - Raster Batch：`32` vs `64`；
    - 调度模式：`Static` vs `Persistent`（及 `P` / `min_blocks` 敏感度）。
- **Step 3D — 最终里程碑 `ncu` 与结果沉淀**：
  - 对最优融合变体采集完整 `ncu`（L1/TEX Throughput、L1 Hit Rate、L2 Total Bytes、SMEM Wavefronts / Bank Conflicts、Top-5 Warp Stalls）；
  - 将实测数据、精度-性能 Pareto 表与 `ncu` 对比沉淀至 `.agents/docs/` 并更新 `.agents/index.md`；
  - 依据 `ncu` 剩余瓶颈决定是否启动下一跳（Deform 方案 4 / `d8` 修复 / Raster 2B / `32×16`）。

---

## 6. 验收标准与质量门禁

| 维度 | 阶段 1（Deform Solo） | 阶段 2（Raster Solo） | 阶段 3（Re-Fused） | 核验方式 |
| --- | --- | --- | --- | --- |
| **同变体一致性** | N/A（单算子） | N/A（单算子） | `rgb_diff == 0.00e+00` 且 `mlp_diff == 0.00e+00` | 5 帧 `bench.py` |
| **相对基线数值质量** | `FP32` 模式 `<= 1e-5`（目标 `0.00e+00`）；`FP16`/`BF16` 模式记录完整分头误差，目标 `<= 1e-3 ~ 1e-2` | 严格 bit-exact：`ref_rgb_max_abs_diff == 0.00e+00` | 同左（Raster 严格 `0.00e+00`，Deform 匹配所选精度档位） | 5 帧 `bench.py --ref-variant tensor_v7_ca` |
| **硬件资源约束（`sm_110`）** | `barriers <= 2`；`M=32` 静态 SMEM `<= 20 KB`；无显著 spill | `barriers <= 2`；`batch=32` SMEM `<= 2 KB`；`r8 <= 40 regs`、`r4 <= 64 regs` | **Active CTAs/SM `== 4`**（或量化论证 `3` 更优）；全 CTA `barriers <= 3` | `ptxas -v` + `ext.resources()` |
| **微架构瓶颈改善** | Global Load Sectors 与 L1/TEX 吞吐大幅下降；SMEM Store Bank Conflicts 趋近 `0` | SMEM Load Wavefronts 明显下降；`barrier` stall 可控 | 融合耗时显著低于 `6.833 ms` 基线，且相对新 solo 之和取得正向融合加速比 | `bench.py` + 里程碑 `ncu` |
| **工程与基线保护** | 原 v7 源码与 `.pt` 快照零改动；多文件职责清晰 | 同左 | 同左；执行前经 `nvidia-smi` 核验空闲 | `git status` + `nvidia-smi` |

---

## 7. 已确认要求、实现建议与待确认事项区分

| 分类 | 具体条目 |
| --- | --- |
| **已确认要求** | ① Fusion-Ready 契约（显式命名 barrier、独立 Scratch、单 tile `__device__` 接口）；② 执行顺序为先 Deform solo → 后 Raster solo → 重新 fuse 联合调参，solo 阶段不做过度调参；③ Deform 先落地主线方案 3（参数化 \(M=16/32/64\)）+ SMEM Bank Conflict 修复，保留多精度算子并测试性能与质量（允许放宽至 `<= 1e-3 ~ 1e-2`）；④ Raster 模板化覆盖 `r8 (8×4)` + `r4 (8×8)` + `batch=32/64`（`2B` 后补）；⑤ 重新 fuse 保留静态配对与 Persistent 双独立 `atomicAdd` 游标双开关对比；⑥ 聚焦 `d4`、暂不修 `d8` 与方案 4；⑦ 保持代码接口清晰可读，按职责拆分多文件，不改动既有 v7 基线。 |
| **实现建议** | ① 推荐 5 文件拆分布局（`fusion_contract.cuh`、`deform_mlp_v8_device.cuh`、`raster_b32_device.cuh`、`fused_v8_kernels.cu`、`bindings_v8.cpp`）；② 若 `sm_110` WMMA 原生支持 `__nv_bfloat16`，在阶段 1 同构接入 `BF16` Backbone 与 `FP16` 对照；③ 在 launcher 侧缓存转换后的 FP16/BF16 Backbone 权重（避免每次 kernel 调用重复转换污染微基准计时）；④ 阶段 0 在 `bench.py` 中补充 5 个 Deform head 的分头 `max/mean/rmse` 统计。 |
| **待确认事项** | 当前无阻塞性待确认事项；可按本 Spec 直接进入阶段 0 与阶段 1 执行。 |
