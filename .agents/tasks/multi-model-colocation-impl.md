# 任务记录：多模型 Deform + Raster Colocation 实现与实测（Stage 1–4，Thor `sm_110`）

- **状态**：Stage 1–4 已完成（done on `thor`；Stage 5 Orin `sm_87` 待接入设备后继续）
- **关联 Spec**：[多模型 Deform + Raster Colocation 架构设计与推进方案 Spec](../specs/multi-model-colocation-design.md)（已确认）
- **关联参考文档**：
  - [Deform + Raster Colocation 参数配置、硬件约束与优化准则](../docs/colocation-design-and-principles.md)
  - [多模型 Deform 计算流程、基线结果、瓶颈分析与优化方案](../docs/deform-models-and-optimization.md)
  - [跨设备环境、硬件规格与资源映射](../docs/environments.md)
- **目标设备与路径**：`thor`（`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 commit `933f00a` 及前置未提交的多模型 Deform 评估工作区）
- **产物目录**：`.cache/multi_model_eval/`（`stage2_ed3dgs_dual.json`、`stage2_ncu/`、`stage3_ed3dgs_coloc/`、`stage3_ncu/`、`stage4_d3dgs_coloc/`、`stage4_ncu/`）
- **更新时间**：2026-12-08

## 1. 目标、范围与已确认约束

- **已完成范围（Thor `sm_110`, 20 SMs, \(N = 111{,}525\), `1352×1014`）**：
  - **Stage 1**：`deform_mlp_v8_device.cuh` 反哺 64-bit `uint2` + 4-lane `__shfl_sync` 加载与 `DeformTailEpilogue`（`kDirectStore` / `kLocalScratchOut` / `kResidualActivate`），保持 4DGS 既有调用接口与运行时 `head` 循环；对 `fused_v8_pers_r8_b64_m64_fp16_c4` 完成编译、`bar == 3` 与单帧数值冒烟回归（不重测 4DGS 性能基线）。
  - **Stage 2**：抽离公共 `coloc_persistent_shell.cuh`（3-slot 控制槽、PTX `ld.global.acquire.gpu.b32`、尾核全组一致退出、`PerDeviceColocWorkspace` 高水位 `cta_scratch` 与 `cudaStreamIsCapturing` 拦截），实现并验证 `ed3dgs_dual_v8` Persistent Solo（`const __grid_constant__` 消零 `112 B` local stack、`34.82 KB` SMEM、`16 KB/CTA` FP32 Per-CTA L2 Scratch）。
  - **Stage 3**：实现 `ed3dgs_coloc_v8_kernels.cu` 与统一评测脚本 `bench_coloc_multi_model.py`，完成 `8R+4D (r8_b64) c4` 与 `4R+4D (r4_b32) c4/c5/c6` 全门禁校验、5 帧 CUDA Graph 评测（`mode=0..5`、`early_stop_mode ∈ {0, 1, 3}`、`min_stop_tiles` 扫描、K1 `clock64()` 重叠率）与 `ncu` 拆解。
  - **Stage 4**：实现 `d3dgs_coloc_v8_kernels.cu`（`4R+8D c3` 与 `c2` 对照，动态 SMEM opt-in `68.9 KB`），按 **MLP + Raster** 核心口径（单独附注 `d3dgs_prefix_solo` `0.155 ms`）完成全门禁校验、5 帧 CUDA Graph 评测、\(\alpha\) 量化、早停扫描与 `ncu` 拆解。
- **关键工程决定**：
  - Stage 2 实测证实 `const __grid_constant__` 传参已将 `local stack` 压至 `0 B`，运行时 `head = 0..4` 与 `ResidualActivateEpilogue` 多分支在 `48–78 regs` 下均零 spill，故**不做 `tail` 编译期 `HeadIdx` 展开**；同时明确 E-D3DGS `dual` Solo/Tail 必须显式指定 `__launch_bounds__(128, 6)`（锁定 `78 regs / 6 CTA/SM`，避免无下限时 `ptxas` 占用 `109 regs` 跌至 `4 CTA/SM` 慢 `+0.77 ms`）。
  - 所有 Colocation 变体默认 `early_stop_mode = 0`；不在 Kernel 1 与尾核间插 `cudaEventRecord`，不在尾核加 `clock64()` / `assignments` 埋点；校验态统一 C++ 侧 `fill_(NaN)` + 2-`int` `done_tiles` 验和 + CUDA Graph 3× `fill_(NaN)` 回放。

## 2. 已落实修改（均为 Thor 本地未提交改动）

- `csrc/include/deform_mlp_v8_device.cuh`（修改）：新增 `load_16h_coalesced_pair`、`kDeformDualScratchStride = 64`、`DeformTailEpilogue` 枚举与三路尾写回（含 `head == 2` 全 32 lanes 无条件 `__shfl_xor_sync` 归一化）。
- `csrc/include/coloc_persistent_shell.cuh`（新增）：3-slot 控制协议、PTX `load_ctrl_acquire`、`claim_coloc_{raster,deform}_tile`、`claim_solo_cursor_tile` 与 Host `PerDeviceColocWorkspace`。
- `csrc/include/deform_ed3dgs_device.cuh`（修改）：新增 `Ed3dgsDualV8Params`、`ed3dgs_dual_v8_tile_device` 与共享 `ed3dgs_dual_v8_persistent_solo_device`。
- `csrc/deform_models_kernels.cu`（修改）：新增 `GSPLAT_DM_KIND == 6`（`ed3dgs_dual_v8_solo_kernel` Persistent Solo + 可选 `GSPLAT_DM_MIN_BLOCKS`）。
- `csrc/ed3dgs_coloc_v8_kernels.cu` & `csrc/bindings_ed3dgs_coloc.cpp`（新增）：E-D3DGS `v8_dual` Persistent Colocation 融合核、Persistent `solo_deform`（`__launch_bounds__(128, 6)`）、`solo_raster_tail` 与 `solo_raster_static`。
- `csrc/d3dgs_coloc_v8_kernels.cu` & `csrc/bindings_d3dgs_coloc.cpp`（新增）：D3DGS `m64_d8c` + `r4_b32`（`4R+8D`）动态 SMEM opt-in Persistent Colocation 融合核与 Persistent `solo_deform`（`__launch_bounds__(256, 3)`）。
- `loader.py`（修改）：注册 `ed3dgs_fused_v8_dual_*`、`ED3DGS_COLOC_VARIANTS`、`D3DGS_COLOC_VARIANTS` 与 `load_coloc_extension()`。
- `bench_coloc_multi_model.py`（新增）：统一多模型 Colocation 校验、5 帧 CUDA Graph 评测与 `--ncu-single-launch` 脚本。
- 正式文档回填：`.agents/docs/deform-models-and-optimization.md`、`.agents/docs/colocation-design-and-principles.md`、`.agents/specs/multi-model-colocation-design.md`、`.agents/index.md`。

## 3. 已验证结果摘要（Thor `sm_110`, \(N = 111{,}525\), `seed=42`, `warmup=10, iters=50`）

1. **Stage 1（4DGS 冒烟回归）**：`fused_v8_pers_r8_b64_m64_fp16_c4` 通过编译（`40 regs, 3 bar, 32 B stack, 37,496 B smem, 4 CTA/SM`；solo deform `80 regs, 0 B stack, 6 CTA/SM`）；frame `000` 校验 `all_finite=True`, `raster_vs_v7=0.000e+00`, `deform_fused_vs_solo=0.000e+00`, `deform_vs_v7_ref=1.061e-02 / 4.117e-05`（零回归）。
2. **Stage 2（`ed3dgs_dual_v8` Persistent Solo）**：
   - 冠军 **`ed3dgs_fused_v8_dual_m64_fp16_d4_c6`**：`78 regs, 0 B stack, 0 spill, 34,820 B SMEM, 3 bar, 6 CTA/SM`；`fill_(NaN)` + CUDA Graph 回放 `all_finite=True`, `MaxAbs=1.889e-04, RMSE=2.488e-05`（`scales: 1.690e-05 / 1.749e-06`, `rotations: 1.889e-04 / 2.182e-05`）；Graph 中位数 **`3.6426 ms`**（较 `v2_m32` `3.911 ms` 快 `1.074×`，较 `v8_split` `3.936 ms` 快 `1.081×`，较 Serial `prefix_fp16` `9.024 ms` 快 **`2.48×`**）。
   - `ncu` 归因：`Off-L2 Miss = 51.7 MB`（`L2 Hit 99.37%`，较 `v8_split` `148.9 MB` 降 **`-65.3%`**）、`Global Load = 24.89M`（较 `v8_split` `46.6M` 降 **`-46.6%`**）、`Local = 0/0`、`SMEM BC = 0.546M`（较 `v2_m32` 低 **`31×`**）。
3. **Stage 3（E-D3DGS `dual` Colocation）**：
   - 全部 4 变体（`r8_b64 c4`, `r4_b32 c4/c5/c6`）严格 `bar == 3`、`SMEM <= 37.4 KB`，`early_stop_mode ∈ {0,1,2,3}` 下 `done_tiles=[5440, 1743]`、Raster `0.0e+00`、Deform `1.889e-04 / 2.488e-05`、CUDA Graph 3× `fill_(NaN)` 回放全通过。
   - **总冠军 `ed3dgs_coloc_v8_r4_b32_m64_fp16_c6`**（`4R+4D @ 6 CTA/SM = 24R+24D`）：Full-N (`es=0`) Graph **`4.6924 ms`**（K1 Overlap `92.6%`, \(\alpha_R=1.189, \alpha_D=1.176\), `ncu`: `4.786 ms`, `Occ 93.5%`, `L1/TEX 76.6%`, `Off-L2 Miss 87.1 MB`），较同版 `mode=3` (`6.320 ms`) 提速 **`1.347×`**，较最优串行 `r8_b64 + dual` (`6.010 ms`) 提速 **`1.281×`**，较 `Serial + r8_b64` (`11.250 ms`) 提速 **`2.398×`**。
   - **早停闭环验证**：`r8_b64 c4`（\(\alpha_D=1.396\)，D 尾段 `47.3%`）开启 `es=1/3` 从 `5.837 → 5.307 ms`（`-0.530 ms`，`ncu` `3.547 + 1.913 ms`）；`r4_b32 c6`（D 尾段 `10.9%`）开启 `es=1, min=0` 微慢 `+0.034 ms`，`min_stop_tiles=200` 精准过滤（`4.695 ms`）。
4. **Stage 4（D3DGS `4R+8D` Colocation，核心口径 MLP + Raster，附注 `d3dgs_prefix_solo = 0.155 ms`）**：
   - `c3`（`56 regs, 32 B stack / 24 B st / 64 B ld, 68,896 B SMEM, 3 bar, 3 CTA/SM`）与 `c2`（`80 regs, 0 B spill, 2 CTA/SM`）全部通过 `es=0..3`、`done_tiles=[5440, 1743]`、Raster `0.0e+00`、D3DGS `8.401e-04 / 1.462e-04` 与 CUDA Graph 3× `fill_(NaN)` 回放门禁；Persistent `solo_deform` (`mode=5`) 将 D3DGS MLP Solo 从 `6.128 ms` 进一步压至 **`5.884 ms`**。
   - **总冠军 `d3dgs_coloc_v8_r4_b32_m64_d8c_c3`**（`12R+24D`）：Full-N (`es=0`) Graph **`7.6153 ms`**（K1 Overlap **`98.70%`**, \(\alpha_R=1.903, \alpha_D=1.160\), `ncu`: `7.714 ms`, `Occ 73.9%`, `L1/TEX 88.5%`, `Loc 19.8M/1.06M`, `Off-L2 Miss 61.6 MB`），较同版 `mode=3` (`8.483 ms`) 提速 **`1.114×`**，较最优串行 `r8_b64 + Persistent D3DGS` (`8.131 ms`) 提速 **`1.068×`**，较 `Serial mlp_nocat + r8_b64` (`12.242 ms`) 提速 **`1.608×`**。
   - **双向早停（`es=3`）与空尾核实证**：`c2`（`8R+16D`, `0 B spill`）因 \(\alpha_R=2.721\) 形成 `29.3%` R-only 尾段致 Full-N 慢至 `9.618 ms`（`0.882×` 负收益）；开启 `es=3`（Deform 停 Raster 交由 `9 CTA/SM` `solo_raster_tail`）骤降至 **`7.9014 ms`**（净赚 **`-1.717 ms`**，Overlap `70.7% → 99.2%`，`ncu`: `K0 6.884 + K1_raster 1.061 + K2_empty_deform 0.006 ms`，实测全组一致空尾核开销仅 **`6 µs`**）。

## 4. 阻塞项与下一步动作

- **当前阻塞**：Orin（`sm_87`）设备尚未接入，Stage 5 延期。
- **下一步**：
  1. 待用户确认后整理/提交 Thor 工作区增量代码与文档；
  2. Orin 接入后执行 Stage 5（三模型 `c3` 档位复测、E-D3DGS `v8_dual` FP32 vs FP16 L2 Scratch 评估、D3DGS Orin 专属单缓冲候选 PK）。
