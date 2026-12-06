# 任务记录：Phase 3（v8 重新 Fuse 与联合资源调优）

- **状态**：已完成（done）
- **结果报告**：[Phase 3：v8 重新 Fuse、联合资源调优与 NCU 剖析报告](../docs/fused-v8-results.md)
- **关联 Spec**：[独立算子优化与重新融合实施方案 Spec](../specs/solo-optimize-and-refuse.md)
- **前置实测报告**：
  - [Thor 融合 Kernel 性能瓶颈定量归因报告](../docs/thor-fused-bottleneck-attribution.md)（基线 `tensor_v7_ca_wide`：`6.833 ms`）
  - [Phase 1：Deform Solo（v8 方案 3 + 多精度）实验结果与 NCU 剖析报告](../docs/deform-v8-solo-results.md)
  - [Phase 2：Raster Solo（v8 小 Batch + 保守椭圆裁剪）实验结果与 NCU 剖析报告](../docs/raster-v8-solo-results.md)
- **目标设备与路径**：`thor`（`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 commit `bc43e00` 及 Phase 1/2 未提交改动）
- **当前执行者**：Antigravity Agent
- **最后更新时间**：2026-11-28

---

## 1. 目标、范围与已确认约束

- **目标**：复用 Phase 1（`deform_mlp_v8_tile_device`）与 Phase 2（`raster_tile_device`）的 Fusion-Ready 设备函数，按 Step 3A → 3B → 3C → 3D 推进静态配对融合、Persistent 双独立 `atomicAdd` 游标融合、Occupancy vs. Memory/L1 带宽网格调优及最终里程碑 `ncu` 剖析与沉淀。
- **基线保护**：`csrc/mixed_tensor_v7_ca.cu`、`csrc/bindings_tensor_v7_ca.cpp`、`csrc/include/deform_mlp_device.cuh` 与 `inputs/*.pt` 保持零改动；`DEFORM_V8_VARIANTS`、`RASTER_V8_VARIANTS` 与 v7 变体不受影响。

---

## 2. 分步执行计划与状态

| 步骤 | 内容与产出 | 验证方式 | 当前状态 |
| --- | --- | --- | :---: |
| **Step 3A** | 实现静态配对融合外壳 `fused_v8_static` 与候选感知分组映射、`mode=0/1/2` 隔离归因 | `ptxas -v` + 5 帧 `bench.py` 双 `0.00e+00` + `CA` 消融 | **done** |
| **Step 3B** | 实现 Persistent + 双独立 `atomicAdd` 游标外壳 `fused_v8_persistent`（`cudaMemsetAsync` 异步清零 + 跨 tile 屏障保护），与 3A 头对头对比 | `ptxas -v` + 5 帧 `bench.py` 双 `0.00e+00` + `blocks` 扫描 + 轻量 `ncu` | **done** |
| **Step 3C** | 基于 Thor `sm_110` 硬件资源包络与 Occupancy-带宽权衡，注册并评测 23 组高价值融合配置，落盘全量关键参数至 `.cache/phase3_grid/grid_summary.{json,csv}` | 全 23 组 `ptxas -v`、`ext.resources()`、5 帧 `bench.py` 双 `0.00e+00`、`clock64()` 重叠率与 `P` 敏感度 | **done** |
| **Step 3D** | 对 4 个 Pareto 前沿变体 + `static_r8_b64_m64_fp16_c3` 采集完整 `ncu` 硬件计数器，沉淀 `.agents/docs/fused-v8-results.md` 并给出下一跳建议 | `.cache/phase3_ncu/ncu_summary.json` 全量核验，L1/TEX `94.89%→66.38%`、L2 `-69.3%`、Spill `0/0` | **done** |

---

## 3. 已落实修改与保存的关键参数产物（均位于 `thor`）

- 修改：`csrc/fused_v8_kernels.cu`（`fused_v8_static` / `fused_v8_persistent` 双调度模式、异步游标清零、零告警清理）。
- 修改：`loader.py`（`FUSED_V8_VARIANTS` 共注册 23 个高价值融合变体）。
- 持久化参数与实测数据产物：
  - `.cache/phase3_grid/grid_summary.json` 与 `.cache/phase3_grid/grid_summary.csv`（23 组配置的全量编译期参数、`ptxas` 寄存器/SMEM/Spill/Barriers、SMEM Carveout 档位与剩余 L1、Active CTAs/Warps、5 帧延迟与加速比、重叠率、全量数值误差）
  - `.cache/phase3_grid/ptxas_records.json`、`.cache/phase3_grid/*_build.log`、`.cache/phase3_grid/*_5f.json`、`.cache/phase3_grid/p_sensitivity.json`
  - `.cache/phase3_ab/`（Step 3A & 3B 隔离归因与 `CA` 消融记录）

---

## 4. Step 3C 全量 23 组高价值配置评测汇总（按 5 帧中位数耗时升序）

> **测试条件**：NVIDIA Thor（`sm_110`，20 SMs，CUDA `13.0`，PyTorch `2.12.0+cu130`，未锁频，执行前 `nvidia-smi` 确认空闲 `0%`）；`inputs/flame_steak_cam00_5f.pt`（5 帧，\(N=111{,}525\)，`1352×1014`），`bench.py --ref-variant tensor_v7_ca --warmup 10 --iters 50`。对比基线 `tensor_v7_ca_wide` = `6.833 ms`。

| 排名 | 变体名 | 调度 | 配比 | `B` | `M` | 精度 | `Regs` | `Spill(St/Ld)` | `SMEM(B)` | `Bar` | `CTA/SM (Warps)` | `剩 L1` | **5 帧融合** | Solo 和 | `vs Solo` | **`vs 6.833ms`** | 重叠% | `ref_rgb / ref_mlp_max` |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `fused_v8_pers_r8_b64_m64_fp16_c3` | Pers | `8R+4D` | 64 | 64 | FP16 | 56 | `0/0` | 37,496 | 3 | `3 (36w)` | 124 KB | **3.8325 ms** | 4.1592 ms | 1.085× | **1.783×** | 81.0% | `0e+00 / 1.13e-02` |
| 2 | `fused_v8_static_r4_b32_m32_fp16_c5` | Stat | `4R+4D` | 32 | 32 | FP16 | 48 | `0/0` | 18,804 | 3 | `5 (40w)` | 156 KB | **3.9781 ms** | 5.1795 ms | 1.302× | **1.718×** | 48.6% | `0e+00 / 1.13e-02` |
| 3 | `fused_v8_pers_r8_b32_m32_fp16` | Pers | `8R+4D` | 32 | 32 | FP16 | 40 | `4/4` | 18,808 | 3 | `4 (48w)` | 156 KB | **3.9885 ms** | 4.8820 ms | 1.224× | **1.713×** | 91.3% | `0e+00 / 1.13e-02` |
| 4 | `fused_v8_pers_r8_b64_m32_fp16` | Pers | `8R+4D` | 64 | 32 | FP16 | 40 | `4/4` | 20,088 | 3 | `4 (48w)` | 156 KB | **4.0069 ms** | 4.8334 ms | 1.206× | **1.705×** | 87.5% | `0e+00 / 1.13e-02` |
| 5 | `fused_v8_static_r8_b64_m32_fp16` | Stat | `8R+4D` | 64 | 32 | FP16 | 40 | `4/4` | 20,084 | 3 | `4 (48w)` | 156 KB | **4.0172 ms** | 4.8343 ms | 1.203× | **1.701×** | 40.1% | `0e+00 / 1.13e-02` |
| 6 | `fused_v8_pers_r8_b32_m64_fp16_c3` | Pers | `8R+4D` | 32 | 64 | FP16 | 56 | `0/0` | 36,216 | 3 | `3 (36w)` | 124 KB | **4.0339 ms** | 4.2023 ms | 1.042× | **1.694×** | 75.5% | `0e+00 / 1.13e-02` |
| 7 | `fused_v8_static_r8_b32_m32_fp16` | Stat | `8R+4D` | 32 | 32 | FP16 | 40 | `4/4` | 18,804 | 3 | `4 (48w)` | 156 KB | **4.0811 ms** | 4.8818 ms | 1.196× | **1.674×** | 42.1% | `0e+00 / 1.13e-02` |
| 8 | `fused_v8_pers_r4_b32_m32_fp16_c6` | Pers | `4R+4D` | 32 | 32 | FP16 | 40 | `0/0` | 18,808 | 3 | `6 (48w)` | 124 KB | **4.1335 ms** | 5.1827 ms | 1.254× | **1.653×** | 78.3% | `0e+00 / 1.13e-02` |
| 9 | `fused_v8_static_r4_b32_m32_fp16_c6` | Stat | `4R+4D` | 32 | 32 | FP16 | 40 | `24/16` | 18,804 | 3 | `6 (48w)` | 124 KB | **4.1380 ms** | 5.1781 ms | 1.251× | **1.651×** | 48.9% | `0e+00 / 1.13e-02` |
| 10 | `fused_v8_pers_r8_b64_m64_fp32_c3` | Pers | `8R+4D` | 64 | 64 | FP32 | 56 | `4/4` | 37,496 | 3 | `3 (36w)` | 124 KB | **4.1992 ms** | 4.6618 ms | 1.110× | **1.627×** | 93.4% | `0e+00 / 0.00e+00` |
| 11 | `fused_v8_pers_r4_b32_m32_fp16_c5` | Pers | `4R+4D` | 32 | 32 | FP16 | 48 | `0/0` | 18,808 | 3 | `5 (40w)` | 156 KB | **4.2465 ms** | 5.1799 ms | 1.220× | **1.609×** | 78.6% | `0e+00 / 1.13e-02` |
| 12 | `fused_v8_static_r4_b32_m32_fp16` | Stat | `4R+4D` | 32 | 32 | FP16 | 64 | `0/0` | 18,804 | 3 | `4 (32w)` | 156 KB | **4.3977 ms** | 5.1816 ms | 1.178× | **1.554×** | 48.0% | `0e+00 / 1.13e-02` |
| 13 | `fused_v8_pers_r4_b32_m32_fp32_c5` | Pers | `4R+4D` | 32 | 32 | FP32 | 48 | `0/0` | 18,808 | 3 | `5 (40w)` | 156 KB | **4.4897 ms** | 5.5695 ms | 1.240× | **1.522×** | 88.2% | `0e+00 / 0.00e+00` |
| 14 | `fused_v8_pers_r4_b32_m32_fp16` | Pers | `4R+4D` | 32 | 32 | FP16 | 64 | `0/0` | 18,808 | 3 | `4 (32w)` | 156 KB | **4.5418 ms** | 5.1785 ms | 1.140× | **1.504×** | 77.8% | `0e+00 / 1.13e-02` |
| 15 | `fused_v8_static_r4_b32_m32_fp32_c5` | Stat | `4R+4D` | 32 | 32 | FP32 | 48 | `0/0` | 18,804 | 3 | `5 (40w)` | 156 KB | **4.5576 ms** | 5.5710 ms | 1.222× | **1.499×** | 48.2% | `0e+00 / 0.00e+00` |
| 16 | `fused_v8_static_r8_b64_m64_fp16_c3` | Stat | `8R+4D` | 64 | 64 | FP16 | 56 | `4/4` | 37,492 | 3 | `3 (36w)` | 124 KB | **4.5720 ms** | 4.1567 ms | 0.909× | **1.494×** | 26.6% | `0e+00 / 1.13e-02` |
| 17 | `fused_v8_static_r8_b64_m32_fp32` | Stat | `8R+4D` | 64 | 32 | FP32 | 40 | `16/44` | 20,084 | 3 | `4 (48w)` | 156 KB | **4.6182 ms** | 5.2248 ms | 1.131× | **1.480×** | 35.3% | `0e+00 / 0.00e+00` |
| 18 | `fused_v8_pers_r8_b64_m32_fp32` | Pers | `8R+4D` | 64 | 32 | FP32 | 40 | `0/0` | 20,088 | 3 | `4 (48w)` | 156 KB | **4.7109 ms** | 5.2246 ms | 1.109× | **1.450×** | 75.8% | `0e+00 / 0.00e+00` |
| 19 | `fused_v8_pers_r4_b32_m32_fp32` | Pers | `4R+4D` | 32 | 32 | FP32 | 64 | `0/0` | 18,808 | 3 | `4 (32w)` | 156 KB | **4.8692 ms** | 5.5694 ms | 1.144× | **1.403×** | 88.6% | `0e+00 / 0.00e+00` |
| 20 | `fused_v8_pers_r8_b64_m64_fp16_c2` | Pers | `8R+4D` | 64 | 64 | FP16 | 80 | `16/12` | 37,496 | 3 | `2 (24w)` | 156 KB | **4.9965 ms** | 4.1567 ms | 0.832× | **1.368×** | 69.7% | `0e+00 / 1.13e-02` |
| 21 | `fused_v8_pers_r8_b64_m32_fp32_c3` | Pers | `8R+4D` | 64 | 32 | FP32 | 54 | `0/0` | 20,088 | 3 | `3 (36w)` | 192 KB | **5.3300 ms** | 5.2252 ms | 0.980× | **1.282×** | 75.2% | `0e+00 / 0.00e+00` |
| 22 | `fused_v8_pers_r4_b32_m64_fp16_c3` | Pers | `4R+4D` | 32 | 64 | FP16 | 80 | `16/12` | 36,216 | 3 | `3 (24w)` | 124 KB | **5.4561 ms** | 4.5045 ms | 0.826× | **1.252×** | 47.5% | `0e+00 / 1.13e-02` |
| 23 | `fused_v8_pers_r4_b32_m64_fp16_c2` | Pers | `4R+4D` | 32 | 64 | FP16 | 107 | `0/0` | 36,216 | 3 | `2 (16w)` | 156 KB | **7.4203 ms** | 4.5005 ms | 0.607× | **0.921×** | 43.6% | `0e+00 / 1.13e-02` |

- **数值门禁**：全部 23 组变体在 5 帧上均达成严格同变体一致 `rgb_diff == 0.00e+00`、`mlp_diff == 0.00e+00`，且 `ref_rgb == 0.00e+00`；所有 `FP32` 变体达成全 5 帧严格 `ref_mlp_max == 0.00e+00`，所有 `FP16` 变体 `ref_mlp_max == 1.13e-02`（`rmse = 4.12e-05`）。
- **Persistent `P`（`blocks`）敏感度（Frame 0）**：
  - `fused_v8_pers_r8_b64_m64_fp16_c3`：`{'40': 4.908, '60': 3.8267, '80': 3.8263, '120': 3.8274}`（`P >= active_ctas × 20` 即达平台最优，低于满载槽位时性能按比例线性退化）。
  - `fused_v8_pers_r8_b32_m32_fp16`：`{'60': 4.5155, '80': 3.9827, '100': 3.9812, '160': 3.9828}`（`P >= active_ctas × 20` 即达平台最优，低于满载槽位时性能按比例线性退化）。
  - `fused_v8_pers_r4_b32_m32_fp32_c5`：`{'80': 4.9007, '100': 4.483, '120': 4.4842, '200': 4.4846}`（`P >= active_ctas × 20` 即达平台最优，低于满载槽位时性能按比例线性退化）。

---

## 5. Step 3D 里程碑 `ncu` 摘要与收尾状态

- **5 变体 `ncu` 采集完成**（产物路径：`.cache/phase3_ncu/*.csv` & `ncu_summary.json`）：
  - **FP16 总冠军 `fused_v8_pers_r8_b64_m64_fp16_c3`**：`3.828 ms`（5F `3.833 ms`，`1.783×`），`L1/TEX = 66.38%`（基线 `94.89%`）、`L2 = 416.9 MB`（`-69.3%`）、`Global Ld = 30.44M`（`-80.1%`）、`Local = 0/0`、`SMEM Bank Conflicts = 1.8K/61.4K`、`Tensor = 9.98%`、Top-3 Stalls `barrier (3.16) / short_scoreboard (2.90) / long_scoreboard (2.69)`。
  - **FP32 无损冠军 `fused_v8_pers_r8_b64_m64_fp32_c3`**：`4.177 ms`（5F `4.199 ms`，`1.627×`，严格 `0.00e+00`），`L1/TEX = 74.11%`、`L2 = 526.5 MB`、`Global Ld = 36.66M`、Top-3 Stalls `barrier (3.00) / wait (2.59) / long_scoreboard (2.58)`。
  - **`4R+4D` 冠军 `fused_v8_static_r4_b32_m32_fp16_c5`**：`4.038 ms`（5F `3.978 ms`，`1.302×` vs solo），`SMEM Ld = 32.48M`（全场最低）、`Local = 0/0`、`WarpCycles/Inst = 12.99`（全场最低），`L2 = 792.7 MB`（Static 权重未热驻）。
  - **`M=32` 满占用代表 `fused_v8_pers_r8_b32_m32_fp16`**：`4.038 ms`（5F `3.989 ms`），`Occ = 92.41% (44.36w/SM)`、`L1 Hit = 78.50%`、`L2 = 470.2 MB`，受限于 `M=32` 的 `51.52M` Global Ld 与 `b32` 的 `barrier (4.89)`。
  - **`M=64` Static 对照 `fused_v8_static_r8_b64_m64_fp16_c3`**：`4.629 ms`（5F `4.572 ms`），`Occ = 50.04% (24.02w/SM)`、`L1 Hit = 54.63%`、`L2 = 582.4 MB`（实锤 Persistent 的占用率与 L1 命中双重收益）。
- **正式报告与索引**：已沉淀至 `.agents/docs/fused-v8-results.md` 并更新 `.agents/index.md`；Phase 3 全部里程碑与门禁已闭环完成。
