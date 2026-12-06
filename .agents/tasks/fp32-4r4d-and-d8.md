# 任务记录：Phase 4（FP32 严格无损 `4R+4D` 补测与协同 `8R+8D` / `4R+8D` 融合探索）

- **状态**：已完成（done）
- **结果报告**：[Phase 4：Backbone FP32 严格无损 `4R+4D` 补测与协同 `8R+8D` / `4R+8D` 融合剖析报告](../docs/fused-v8-fp32-4r4d-and-d8-results.md)
- **关联前置报告**：
  - [Phase 3：v8 重新 Fuse、联合资源调优与 NCU 剖析报告](../docs/fused-v8-results.md)
  - [v8 融合 Kernel 设计准则、硬件资源权衡与跨负载/跨架构演进分析](../docs/fused-v8-design-principles-and-scaling.md)
- **目标设备与路径**：`thor`（`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 commit `bc43e00` 及 Phase 1–3 本地未提交改动）
- **产物目录**：`.cache/phase4_fp32_d8/`
- **执行者与更新时间**：Antigravity，2026-11-29

## 1. 目标、范围与硬约束

- **Track 1（已完成）**：补测 `4R+4D` FP32 更高 `CTA/SM` 配置（`M=32 c6` Pers/Static；`M=64 c4/c5/c6` Pers 与 `c5` Static），保持 `ChunkRows = TileRows` 完整权重复用。
- **Track 2（已完成）**：实现单 CTA 内 `8` Deform warps（`256 threads`）共享单份 `DeformScratchV8<TileRows>`、`NamedBarrierSync<kDeformBarId, 256>`（全 CTA `bar == 3`）的 `8R+8D` 与 `4R+8D` 融合内核，支持 `kRowSplit` 与 `kColSplit` 两种编译期协同切分；完成 14 组配置（12 组 FP32 + 2 组 FP16 对照）5 帧评测、重叠率采集与 `mode=0/1/2` 壳内拆解。
- **Track 3（已完成）**：对 6 组代表 FP32 配置采集完整 36 项 `ncu` 硬件计数器（并与 Phase 3 P0 `b64_m64_fp32_c4` 并列归因对比），沉淀正式报告并更新索引。
- **工程边界核验**：`csrc/mixed_tensor_v7_ca.cu`、`csrc/bindings_tensor_v7_ca.cpp`、`csrc/include/deform_mlp_device.cuh` 与 `inputs/*.pt` 零改动；既有 `DEFORM_V8_VARIANTS`、`RASTER_V8_VARIANTS` 与已有 `FUSED_V8_VARIANTS` 行为未受影响。

## 2. 已落实修改

- `csrc/include/deform_mlp_v8_device.cuh`：新增 `DeformCoopMode`（`kRowSplit` / `kColSplit`）与默认 `DeformWarps = 4` 的 `4 / 8` warp 模板支持，共享单份 `DeformScratchV8` 且严格保持 FP32 `fmaf` 顺序与无冲突 `half2` 写回。
- `csrc/fused_v8_kernels.cu`：新增 `GSPLAT_V8_DEFORM_WARPS`（默认 `4`）与 `GSPLAT_V8_DEFORM_COOP_MODE`（默认 `0`），将 `kDeformThreads` 与 `NamedBarrierSync<kDeformBarId, kDeformThreads>` 统一贯通至 standalone 与 fused 内核。
- `loader.py`：在 `FUSED_V8_VARIANTS` 末尾新增 6 组 Track 1 变体与 14 组 Track 2 变体（共 20 组），对既有 `4D` 变体不附加额外宏保持兼容。
- `.agents/docs/fused-v8-fp32-4r4d-and-d8-results.md` 与 `.agents/index.md`：沉淀完整实验报告并更新索引。

## 3. 关键验证与实测摘要

- **数值与资源门禁**：全部 18 组新增 FP32 变体全 5 帧（`bench.py --input inputs/flame_steak_cam00_5f.pt --ref-variant tensor_v7_ca --warmup 10 --iters 50`）严格达成 `rgb_diff == 0.00e+00`、`mlp_diff == 0.00e+00`、`ref_rgb == 0.00e+00`、`ref_mlp_max == 0.00e+00`；2 组 FP16 对照达成 `rgb_diff / mlp_diff / ref_rgb == 0.00e+00`、`ref_mlp_max == 1.13e-02`；全部 20 组变体 `ptxas -v` 核验 `barriers == 3`。
- **Track 1 胜出**：`fused_v8_pers_r4_b32_m64_fp32_c6` 达 **`4.1725 ms`**（`1.638×` vs `6.833 ms`、`1.201×` vs solo、重叠 `81.4%`），刷新 `4R+4D` FP32 严格无损纪录（`c5` 为 `4.3071 ms`，`m32_c6` 为 `4.4803 ms`）。
- **Track 2 胜出与新纪录**：
  - Solo Deform 新纪录（`kColSplit` `d8c`, `0 B` spill）：FP32 **`2.311 ms`**（`-5.2%` vs `4D` `2.436 ms`）、FP16 **`1.731 ms`**（`-10.4%` vs `4D` `1.932 ms`）。
  - 融合态 `kColSplit`（`fused_v8_pers_r8_d8c_b64_m64_fp32_c3`: **`4.4440 ms`**、`Loc = 2.51M` `-69.4%`）优于 `kRowSplit`（`fused_v8_pers_r8_d8_b64_m64_fp32_c3`: `4.7143 ms`、`Loc = 0/0` 但 `Global Ld = 57.10M`）；`4R+8D` 最优为 `fused_v8_pers_r4_d8c_b32_m64_fp32_c4`（`5.0953 ms`，壳内 `D(m1) = 2.432 ms` 最快但 `16R` 导致 `R(m0) = 3.974 ms`）。
- **Track 3 `ncu` 归因结论**：在 `flame_steak`（\(N=111\text{k}\)）均衡负载下，`fused_v8_pers_r8_b32_m64_fp32_c4`（`3.954 ms` / `ncu 3.993 ms`，`Occ 95.2%`，重叠 `95.4%`）仍保持 FP32 严格无损总冠军；协同 `8D`（`d8c`）在 `Local Sectors (-69.4%)` 与 Deform 单侧吞吐上优势显著，但因 `24R+24D` / `16R+32D` 削弱 Raster 并发 tile 数与 warp 配额产生尾段空转，其真正主战场在于 `solo_D >> solo_R` 的大规模高斯或更深 MLP 负载。

## 4. 阻塞与后续建议

- **当前阻塞**：无；全部三轨已闭环完成。
- **未提交改动**：`csrc/include/deform_mlp_v8_device.cuh`、`csrc/fused_v8_kernels.cu`、`loader.py`、`.agents/docs/fused-v8-fp32-4r4d-and-d8-results.md`、`.agents/tasks/fp32-4r4d-and-d8.md`、`.agents/index.md`（均位于 `thor` 本地工作区，待用户决定是否统一 commit）。
