# 任务记录：Phase 0 与 Phase 1（评测增强与 Deform Solo 多精度实现）

- **状态**：已完成（done）
- **关联 Spec**：[独立算子优化与重新融合实施方案 Spec](../specs/solo-optimize-and-refuse.md)
- **结果报告**：[Phase 1：Deform Solo（v8 方案 3 + 多精度）实验结果与 NCU 剖析报告](../docs/deform-v8-solo-results.md)
- **目标设备与路径**：`thor`（`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 commit `bc43e00`）
- **当前执行者**：Antigravity Agent
- **最后更新时间**：2026-11-28

---

## 1. 目标、范围与已确认约束

- **目标**：完成 Spec 中的 **Phase 0**（`bench.py` 基线对照与分头误差统计）与 **Phase 1**（Fusion-Ready 契约脚手架 + Deform Solo 方案 3 + SMEM Store Bank Conflict 修复 + 多精度 Backbone 算子性能与质量评测）。
- **已确认决定与边界**：
  - 严格采用 Fusion-Ready 契约：独立 `__device__` 单 tile 接口、显式命名 `bar.sync`（Deform 固定 `bar 2`，禁止 `__syncthreads()`）、独立 `Scratch`。
  - 保留不同精度算子（`FP32` Backbone、`FP16` WMMA Backbone、`BF16` WMMA Backbone），系统评测不同精度与行块参数 \(M \in \{16, 32, 64\}\) 下的性能与数值质量（含 5 个 Deform head 分头误差）。
  - 保持代码接口清晰可读，按职责拆分为多文件，不改动原有 v7 基线源码与 `.pt` 快照。

---

## 2. 拆解后的实现阶段与状态

| 阶段 | 内容与产出 | 验证方式 | 当前状态 |
| --- | --- | --- | :---: |
| **Stage 0** | 增强 `bench.py`：支持 `--ref-variant` 基线对照、Deform 5 头 `max/mean/rmse` 误差、以及 `--solo-mlp-only` / `--solo-raster-only` 模式 | `tensor_v7_ca_wide --ref-variant tensor_v7_ca` 5 帧全 `0.00e+00` | **done** |
| **Stage 1A** | 建立多文件 Fusion-Ready 骨架：`fusion_contract.cuh`、`deform_mlp_v8_device.cuh`、`fused_v8_kernels.cu`、`bindings_v8.cpp`、`loader.py` v8 注册 | 首次编译通过，`deform_v8_m16_fp32` 相对基线严格 `0.00e+00` | **done** |
| **Stage 1B** | 消除 SMEM Store Bank Conflicts（`half2` 写入 + direct register tail epilogue）+ 方案 3 跨 micro-tile 寄存器级权重复用 + `__shared__` 参数去 spill | `M=32/64 FP32` 零 spill、严格 `0.00e+00`，延迟降至 `2.999 ms` / `2.437 ms` | **done** |
| **Stage 1C** | 接入 `FP16` 与 `BF16` WMMA Backbone trait（launcher 侧缓存转置权重，不改 `.pt` 输入） | 编译通过 + 5 帧基线对照校验完成 | **done** |
| **Stage 1D** | 全矩阵性能与质量评测（`FP32 / FP16 / BF16` × `M=16 / 32 / 64`，共 9 变体） | `.cache/phase1_matrix/*.json` 全量采集与分头误差汇总 | **done** |
| **Stage 1E** | 里程碑 `ncu` 剖析（`deform_v8_m32_fp32`、`deform_v8_m32_fp16`、`deform_v8_m64_fp16`）与文档沉淀 | Global Load `-66.5%~-84.9%`，SMEM Store Bank Conflicts `-97%`，L2 流量 `-83%~-85%` | **done** |

---

## 3. 已落实修改（未提交文件，均位于 `thor`）

- 新增：`csrc/include/fusion_contract.cuh`
- 新增：`csrc/include/deform_mlp_v8_device.cuh`
- 新增：`csrc/fused_v8_kernels.cu`
- 新增：`csrc/bindings_v8.cpp`
- 修改：`loader.py`（新增 `DEFORM_V8_VARIANTS` 及 v8 编译路径，保留原 v7 路径不变）
- 修改：`bench.py`（新增 `--ref-variant`、分头误差指标、`--solo-mlp-only` / `--solo-raster-only`）
- 新增文档：`.agents/docs/deform-v8-solo-results.md`、`.agents/specs/solo-optimize-and-refuse.md`、`.agents/tasks/deform-solo-phase0-1.md`；更新 `.agents/index.md`
- 既有基线文件 `csrc/mixed_tensor_v7_ca.cu`、`csrc/bindings_tensor_v7_ca.cpp`、`csrc/include/deform_mlp_device.cuh` 均保持零改动。

---

## 4. 已执行验证与结果摘要

- `nvidia-smi`：执行前确认 GPU 空闲。
- Stage 0：`tensor_v7_ca_wide --ref-variant tensor_v7_ca` 5 帧 `ref_rgb=0.00e+00`, `ref_mlp_max=0.00e+00`。
- Stage 1D（9 变体，5 帧 `warmup=10, iters=50`）：
  - `deform_v8_m32_fp32`：`2.999 ms`（`1.63×`），`0.00e+00`，`48 regs / 17.5 KB SMEM / 0 B spill`；
  - `deform_v8_m64_fp32`：`2.437 ms`（`2.01×`），`0.00e+00`，`80 regs / 34.9 KB SMEM / 0 B spill`；
  - `deform_v8_m32_fp16`：`2.612 ms`（`1.88×`），`rmse=3.97e-05`，`48 regs / 17.5 KB SMEM / 0 B spill`；
  - `deform_v8_m64_fp16`：`1.932 ms`（`2.54×`），`rmse=3.97e-05`，`95 regs / 34.9 KB SMEM / 0 B spill`；
  - `BF16` 耗时与 `FP16` 持平，但分头 RMSE 约为 `FP16` 的 `4.5×`。
- Stage 1E（`ncu` 里程碑）：`deform_v8_m64_fp16` 将 Global Load Sectors 从 `144.54M` 压至 `21.81M`（`-84.9%`），SMEM Store Bank Conflicts 从 `2.68M` 压至 `82.8K`（`-96.9%`），L2 总流量从 `780.0 MB` 压至 `113.7 MB`（`-85.4%`），L1/TEX 等效预算从 `4.82 ms-eq` 降至 `1.55 ms-eq`（`-67.8%`）。

---

## 5. 阻塞条件与下一项具体动作

- **阻塞条件**：无。
- **下一项具体动作**：等待用户确认后，启动 **Phase 2（Raster Solo 模板化小 Batch + 保守椭圆裁剪：`csrc/include/raster_b32_device.cuh`）** 并衔接 **Phase 3（双调度开关重新 Fuse 与联合调优）**。
