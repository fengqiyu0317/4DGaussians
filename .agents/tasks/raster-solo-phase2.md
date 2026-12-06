# 任务记录：Phase 2（Raster Solo 模板化小 Batch + 保守椭圆裁剪实现与评测）

- **状态**：已完成（done）
- **关联 Spec**：[独立算子优化与重新融合实施方案 Spec](../specs/solo-optimize-and-refuse.md)
- **设计参考**：[Raster 小 Batch 与 Warp 级裁剪优化设计参考](../docs/raster-small-batch-warp-culling-design.md)
- **结果报告**：[Phase 2：Raster Solo（v8 小 Batch + 保守椭圆裁剪）实验结果与 NCU 剖析报告](../docs/raster-v8-solo-results.md)
- **目标设备与路径**：`thor`（`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 commit `bc43e00` 与 Phase 1 未提交改动）
- **当前执行者**：Antigravity Agent
- **最后更新时间**：2026-11-28

---

## 1. 目标、范围与已确认约束

- **目标**：按 Fusion-Ready 契约实现模板化单 tile Raster 设备函数 `raster_tile_device<RasterWarps, BatchSize>`（`csrc/include/raster_b32_device.cuh`），接入 v8 solo 评测链路，完成 `r8 / r4 × batch=32 / 64`（4 变体）的 bit-exact 校验、硬件资源门禁核验、5 帧微基准评测及代表变体里程碑 `ncu` 剖析。
- **已确认决定与边界**：
  - 严格遵守 Fusion-Ready 契约：固定使用 `kRasterBarId = 1`（`bar.sync 1` / `bar.red.popc.u32 ..., 1`），禁用 `__syncthreads()`；独立 `RasterScratchB32<BatchSize>`；单 tile `__device__` 入口。
  - 覆盖形态 1（`r8`, `8×4`, P=1）与形态 2A（`r4`, `8×8` + 竖向 `1×2` 双像素 ILP, P=2），暴露 `BatchSize ∈ {32, 64}` 编译期参数（形态 2B 暂不实现）。
  - 数值门禁：5 帧 `--solo-raster-only --ref-variant tensor_v7_ca` 必须严格 `ref_rgb_max_abs_diff == 0.00e+00`。
  - 资源门禁：`r8 <= 40 regs`、`r4 <= 64 regs`、`batch=32` 时 `RasterScratch <= 2 KB`、硬件 barriers `<= 2`，控制 register spill。
  - 严禁修改既有 v7 基线源码（`csrc/mixed_tensor_v7_ca.cu`、`csrc/bindings_tensor_v7_ca.cpp`、`csrc/include/deform_mlp_device.cuh`）与 `inputs/*.pt` 快照；保持 `DEFORM_V8_VARIANTS` 与原 v7 变体不受影响。

---

## 2. 拆解后的实现阶段与状态

| 阶段 | 内容与产出 | 验证方式 | 当前状态 |
| --- | --- | --- | :---: |
| **Stage 2A** | 实现 `csrc/include/raster_b32_device.cuh`（`RasterParamsV8`、`RasterScratchB32<BatchSize>`、协同属性拆分加载、`__ballot_sync` 保守椭圆裁剪、`r8` 与 `r4` 形态） | 静态检查 + 4 变体编译零告警通过 | **done** |
| **Stage 2B** | 接入 `csrc/fused_v8_kernels.cu`、`csrc/bindings_v8.cpp`（沿用既有绑定）与 `loader.py`（新增 `RASTER_V8_VARIANTS`） | `ptxas -v` 确认 `r8 <= 38 regs`、`r4 <= 56 regs`、`0 B` spill、`2 barriers` | **done** |
| **Stage 2C** | 5 帧 `bench.py --solo-raster-only --ref-variant tensor_v7_ca` 全矩阵验证与资源/性能汇总 | `.cache/phase2_matrix/*.json` 全量采集，4 变体全部严格 `0.00e+00` | **done** |
| **Stage 2D** | 采集代表变体（`raster_v8_r8_b32`、`raster_v8_r4_b32`、`raster_v8_r8_b64`）里程碑 `ncu` 剖析 | SMEM Load Wavefronts `-42.2%` / `-67.8%`，L1/TEX 等效预算 `-37.9%` / `-59.4%` | **done** |
| **Stage 2E** | 沉淀实测报告至 `.agents/docs/raster-v8-solo-results.md`，更新 `.agents/index.md` 与本任务记录 | `git status` 确认 v7 基线与 `.pt` 快照零改动 | **done** |

---

## 3. 已落实修改（未提交文件，均位于 `thor`）

- 新增：`csrc/include/raster_b32_device.cuh`
- 修改：`csrc/fused_v8_kernels.cu`（新增 `gsplat_v8_raster_standalone_kernel`、`prepare_raster_v8`、`gsplat_v8_raster_forward` 及资源查询，保留 `deform` 路径不变）
- 修改：`loader.py`（新增 `RASTER_V8_VARIANTS`，保留 `DEFORM_V8_VARIANTS` 与 v7 变体不变）
- 新增文档：`.agents/docs/raster-v8-solo-results.md`、`.agents/tasks/raster-solo-phase2.md`；更新 `.agents/index.md`
- 基线保护：`git diff --stat csrc/mixed_tensor_v7_ca.cu csrc/bindings_tensor_v7_ca.cpp csrc/include/deform_mlp_device.cuh` 输出为空（零改动）。

---

## 4. 已执行验证与结果摘要

- `nvidia-smi`：全部编译与 GPU 测试前确认 Thor GPU 空闲（`0%`）。
- 5 帧 `bench.py --input inputs/flame_steak_cam00_5f.pt --solo-raster-only --ref-variant tensor_v7_ca --warmup 10 --iters 50`：
  - `raster_v8_r8_b32`：`2.269 ms`（`1.36×`），`37 regs / 1,280 B SMEM / 0 B spill / 2 barriers`，全 5 帧 `0.00e+00`；
  - `raster_v8_r8_b64`：`2.226 ms`（`1.38×`），`38 regs / 2,560 B SMEM / 0 B spill / 2 barriers`，全 5 帧 `0.00e+00`；
  - `raster_v8_r4_b32`：`2.570 ms`（`1.20×`），`52 regs / 1,280 B SMEM / 0 B spill / 2 barriers`，全 5 帧 `0.00e+00`；
  - `raster_v8_r4_b64`：`2.645 ms`（`1.16×`），`56 regs / 2,560 B SMEM / 0 B spill / 2 barriers`，全 5 帧 `0.00e+00`。
- 里程碑 `ncu`（`.cache/phase2_matrix/*_ncu.csv`）：
  - `raster_v8_r8_b32`：SMEM Load Wavefronts `20.11M`（`-42.2%`），L1/TEX `40.81%`（`0.926 ms-eq`），`barrier` stall `4.66`，Local Sectors `0/0`；
  - `raster_v8_r8_b64`：SMEM Load Wavefronts `20.16M`（`-42.1%`），L1/TEX `42.08%`（`0.937 ms-eq`），`barrier` stall `3.40`（`-27.0%` vs `b32`），Local Sectors `0/0`；
  - `raster_v8_r4_b32`：SMEM Load Wavefronts `11.20M`（`-67.8%`），L1/TEX `23.56%`（`0.605 ms-eq`），`short_scoreboard` `0.96`，`barrier` stall `2.87`，Local Sectors `0/0`。

---

## 5. 阻塞条件与下一步

- **当前阻塞**：无。
- **下一项具体动作**：进入 Spec 阶段 3（Re-Fused）：先落地 Step 3A（`fused_v8_static` 静态配对融合外壳）与 Step 3B（`fused_v8_persistent` 双独立 `atomicAdd` 游标外壳），重点头对头评测 `4R+4D (r4_b32 + m32_fp16)` 与 `8R+4D (r8_b32/b64 + m32/m64_fp16)`。
