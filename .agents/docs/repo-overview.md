# 项目代码仓库概览与运行方式

> 本文档为设备无关的仓库架构、数据契约与常用命令说明。各目标设备（Thor / Orin 等）的硬件规格、路径映射、环境配置与跨设备同步约定见 [跨设备环境与硬件规格](environments.md)；面向外部渲染管线的内核集成、变体命名解码与推荐变体清单见 [端到端集成、参数解码与推荐 Kernel 使用指南](integration-and-usage-guide.md)。

---

## 1. 项目定位与依赖边界

`gsplat-ca-bench` 是面向 **Dynamic 3D Gaussian Splatting (Dynamic 3DGS)** 推理算子的独立 CUDA 微基准与内核实验仓库，用于脱离完整训练/渲染管线，直接开展以下三类工作：

1. **Rasterization 独立优化**：基于真实渲染快照评测光栅化内核延迟、资源占用与 `ncu` 微架构瓶颈；
2. **多模型 Deform 串行 vs 融合评估**：横向覆盖 **4DGaussians**、**E-D3DGS** 与 **Deformable-3D-Gaussians** 三类代表性动态 3DGS 架构；
3. **Deform + Raster 异构同 SM Colocation**：在统一 `Fusion-Ready` 同步契约下，实现三模型的异构子组同 CTA/同 SM 并发调度、自适应早停与硬件边界评测。

**依赖与边界**：
- **纯评测路径**（`bench.py`、`bench_deform_models.py`、`bench_coloc_multi_model.py`）：仅依赖 PyTorch（CUDA）、`nvcc` 与本地输入快照（`inputs/*.pt`），**不依赖**上游 `4DGaussians`、`E-D3DGS`、`Deformable-3D-Gaussians` 或独立 CUTLASS 头文件（SM80+ 异步拷贝统一使用标准内联 PTX `cp.async`）。
- **外部内核调用路径**：外部渲染器仅需引入 `loader.py` + `csrc/`，详见 [integration-and-usage-guide.md](integration-and-usage-guide.md)。
- **快照抓取路径**（`dump_inputs.py`）：仅在需要生成新 `.pt` 快照时，依赖同级 `../4DGaussians` 源码、其 `gsplat` 运行环境及只读 checkpoint/数据集。
- **不在仓库范围**：模型训练、视频编解码、完整双槽相机投影/排序渲染管线。

---

## 2. 目录结构与核心模块

### 2.1 现有已落地模块

| 相对路径 | 职责与核心符号 |
| --- | --- |
| `csrc/include/fusion_contract.cuh` | **Fusion-Ready 跨算子同步契约**：定义静态命名 barrier ID（`kRasterBarId = 1`、`kDeformBarId = 2`）、`NamedBarrierSync<BarId, Threads>` 与 `subgroup_popc<BarId, Threads>`，严禁在可融合设备函数内调用 `__syncthreads()`。 |
| `csrc/include/coloc_persistent_shell.cuh` | **多模型 Persistent Colocation 公共基础设施**：3-slot 无竞态自适应早停控制协议（`ctrl[0..2]` + `load_ctrl_acquire`）、子组一致领 tile 辅助函数（`claim_solo_cursor_tile`）以及带高水位复用与 `cudaStreamIsCapturing` 保护的 `PerDeviceColocWorkspace`。 |
| `csrc/include/deform_mlp_device.cuh` | 原 `4DGaussians` `v7` 设备端 WMMA Deform MLP 实现（只读基线，不修改）。 |
| `csrc/mixed_tensor_v7_ca.cu`、`csrc/bindings_tensor_v7_ca.cpp` | 原 `4DGaussians` `v7` 融合与同源独立算子实现及 PyBind11 绑定（只读基线，不修改）。 |
| `csrc/include/deform_mlp_v8_device.cuh` | `4DGaussians` `v8` 大行块 Activation-Stationary Deform MLP 设备实现（`DeformMlpV8Params`、`DeformScratchV8`、`deform_mlp_v8_tile_device`，含 64-bit `uint2` 合并加载与可复用 `DeformTailEpilogue`，支持 `FP32/FP16/BF16`、`M ∈ {16,32,64}`、`ChunkRows` 及 `4D / 8D(kRowSplit, kColSplit)`）。 |
| `csrc/include/raster_b32_device.cuh` | `v8` 模板化小 Batch + `__ballot_sync` 保守椭圆裁剪 Raster 设备实现（`RasterScratchB32<BatchSize>`、`raster_tile_device<RasterWarps, BatchSize>`，支持 `8R/4R × batch=32/64`）。 |
| `csrc/fused_v8_kernels.cu`、`csrc/bindings_v8.cpp` | `4DGaussians` `v8` 独立与 Static / Persistent 双调度融合核入口及 PyBind11 绑定（导出 `forward`、`raster_forward`、`mlp_forward`、`resources`、`standalone_resources`）。 |
| `csrc/include/deform_ed3dgs_device.cuh` | `E-D3DGS` 融合设备实现（遵守 `fusion_contract.cuh`，零 CUTLASS 依赖）：包含 PTX `cp.async` 双缓冲 `ed3dgs_v2_tile_device<TileRows>`、残差激活核 `ed3dgs_residual_activate_block_device`，以及复用 `DeformScratchV8` + Per-CTA FP32 L2 Scratch 的单核双分支 `ed3dgs_dual_v8_tile_device` / `ed3dgs_dual_v8_persistent_solo_device`。 |
| `csrc/include/deform_d3dgs_device.cuh` | `Deformable-3D-Gaussians`（Blender `D8/W256`）设备实现（遵守 `fusion_contract.cuh`）：包含解耦前缀 `d3dgs_timenet_block_device` + `d3dgs_pe_pack_tile_device`、复现上游 `MlpScratch` 的 `d3dgs_upstream_tile_device`，以及紧凑 ping-pong FP16 SMEM + 64-bit 合并加载 + `N=16` 双列分块的 `d3dgs_v8_segment_tile_device`。 |
| `csrc/deform_models_kernels.cu`、`csrc/bindings_deform_models.cpp` | 多模型 Deform Solo 编译期变体入口（`GSPLAT_DM_KIND` 1–6，含 E-D3DGS `v8_dual` Persistent 与动态 SMEM opt-in）及统一 `forward(inputs)` / `resources()` PyBind11 绑定。 |
| `csrc/ed3dgs_coloc_v8_kernels.cu`、`csrc/bindings_ed3dgs_coloc.cpp` | `E-D3DGS` `v8_dual` + `Raster v8` Persistent Colocation 内核与 PyBind11 绑定（支持 `mode=0..5`、`early_stop_mode=0..3`、`profile`、`verify_counts`）。 |
| `csrc/d3dgs_coloc_v8_kernels.cu`、`csrc/bindings_d3dgs_coloc.cpp` | `Deformable-3D-Gaussians` `v8`（`4R+8D` 列切分）+ `Raster v8` Persistent Colocation 内核与 PyBind11 绑定（动态 SMEM opt-in + 统一 `mode=0..5` / `early_stop_mode=0..3` 契约）。 |
| `loader.py` | Lazy JIT 编译加载器：管理 4DGS 变体（`load_extension()`）、多模型 Deform Solo 变体（`ED3DGS_VARIANTS` / `D3DGS_VARIANTS`，`load_deform_model_extension()`）及多模型 Colocation 变体（`ED3DGS_COLOC_VARIANTS` / `D3DGS_COLOC_VARIANTS`，`load_coloc_extension()`）。 |
| `dump_inputs.py` | 从 `4DGaussians` 抓取真实帧 `raster` + 下一帧 `deform_features` 与打包权重，生成 `gsplat_ca_bench_snapshot_v1` `.pt` 快照。 |
| `bench.py` | `4DGaussians` 融合 vs 独立算子微基准：支持 `--variant`、`--ref-variant`、`--solo-mlp-only`、`--solo-raster-only`、`--blocks`、`--mode`、`--candidate-aware`、`--json-out`。 |
| `synthetic_deform_inputs.py` | 多模型 Deform 合成输入/权重生成器与纯 PyTorch FP32 参考实现（`resolve_num_gaussians`、`build_ed3dgs_inputs`、`build_d3dgs_inputs`、`ed3dgs_reference_fp32`、`d3dgs_reference_fp32`）；默认严格从 `--raster-pt` 读取真实 \(N\)，保留默认关闭的 `--num-gaussians` 覆写开关。 |
| `bench_deform_models.py` | 多模型 Deform Solo 统一评测脚本（`--model {ed3dgs, d3dgs, all}`、`--mode {serial, fused, all}`、`--variants`、`--graph/--no-graph`、`--verbose-build`、`--ncu-single-launch`），强制 `allow_tf32=False`、`allow_fp16_reduced_precision_reduction=False`。 |
| `bench_coloc_multi_model.py` | E-D3DGS & D3DGS Colocation 统一校验与 CUDA Graph 评测脚本（`--variant`、`--verify`、`--bench`、`--modes`、`--early-stop-configs`、`--profile-overlap`、`--ncu-single-launch`）。 |
| `env.sh` | 本地运行环境入口：激活虚拟环境、设置 `TORCH_CUDA_ARCH_LIST` 并将 JIT 编译缓存隔离至仓库内 `.cache/`。 |
| `inputs/`、`.cache/` | 本地输入快照与编译/评测中间产物目录（均被 `.gitignore` 忽略，不入库）。 |

### 2.2 后续待拓展方向

- **Orin（`sm_87`）实测迁移（Stage 5）**：在 Jetson AGX Orin 上按 `164 KB` SMEM 上限复核三模型最优变体与 `c2/c3/c5` 占用率配置（详见 [colocation-design-and-principles.md](colocation-design-and-principles.md) §4.2 与 [specs/multi-model-colocation-design.md](../specs/multi-model-colocation-design.md)）。
- **外部渲染器增强项（按需）**：E-D3DGS / D3DGS 真实 checkpoint 快照导出器、支持外部预分配输出缓冲区的零分配绑定重载。

---

## 3. 输入数据契约

### 3.1 真实 Raster 快照（`gsplat_ca_bench_snapshot_v1`）

以当前基准快照 `inputs/flame_steak_cam00_5f.pt`（5 帧，磁盘 `116.05 MiB`，约 `23.17 MiB / 帧`）为例，Python `dict` 包含：
- **元信息**：`schema`、`model`、`source`、`iteration`、`gaussians`（真实高斯数 \(N = 111{,}525\)）。
- **`mlp_weights`**（4DGS 全局共享，6 个 CPU Tensor，共 `0.202 MiB`）：`backbone_weight [32,128]`（FP32）、`backbone_bias [128]`（FP32）、`first_weights [5,128,128]`（FP16）、`first_biases [5,128]`（FP32）、`packed_tail_weights [112,128]`（FP16）、`tail_biases [59]`（FP32）。
- **`frames`**（每帧包含第 \(t\) 帧光栅化输入与第 \(t+1\) 帧 `deform_features [N, 32]` FP32）：
  - 标量：`index`、`next_index`、`time`、`next_time`、`width`（`1352`）、`height`（`1014`）；
  - `raster`（7 个 CPU Tensor）：`means [1,N,2]`、`conics [1,N,3]`、`colors [1,N,4]`（RGB+D）、`opacity [1,N]`、`offsets [1,64,85]`（`int32`，`5,440` 个 `16×16` tiles）、`ids [~1.383M]`（`int32`）、`background [1,4]`。

### 3.2 多模型合成输入对齐规则

- `E-D3DGS` 与 `Deformable-3D-Gaussians` 在 `synthetic_deform_inputs.py` 中使用固定 CPU 随机种子（默认 `seed=42`）生成确定性输入与权重，**默认严格读取 `--raster-pt` 中的真实 \(N\)**，确保 Deform 评测与真实 Raster 画像处于同一规模 \(N\) 下可横向比对；
- `--num-gaussians` 覆写开关默认关闭（`None`），仅在显式扫描不同规模（如 \(N=50\text{k}\) 或 \(500\text{k}\)）时启用。

---

## 4. 通用运行与评测命令

> 执行任何 GPU 计时或 `ncu` 采集前，必须先运行 `nvidia-smi` 确认设备无其他计算任务（`GPU-Util = 0%`）。

```bash
source env.sh

# 1) 4DGS v8 融合与独立算子评测（相对 v7 基线校验数值）
CUDA_VISIBLE_DEVICES=0 python bench.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant fused_v8_pers_r8_b64_m64_fp16_c4 \
  --ref-variant tensor_v7_ca \
  --warmup 10 --iters 50

# 2) 多模型 Deform Serial / Fused 评测（默认读取 .pt 真实 N）
CUDA_VISIBLE_DEVICES=0 python bench_deform_models.py \
  --model all --mode all \
  --raster-pt inputs/flame_steak_cam00_5f.pt \
  --warmup 10 --iters 50 \
  --json-out .cache/multi_model_eval/all_models.json

# 3) E-D3DGS / D3DGS Colocation 门禁校验 + 5 帧 CUDA Graph 评测
CUDA_VISIBLE_DEVICES=0 python bench_coloc_multi_model.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant ed3dgs_coloc_v8_r4_b32_m64_fp16_c6 \
  --verify --bench --profile-overlap \
  --early-stop-configs 0:0,3:0 \
  --warmup 10 --iters 50

# 4) 多模型 Colocation 单趟 NVTX 精准 ncu 采集（仅捕获 bench_target 范围）
CUDA_VISIBLE_DEVICES=0 ncu --clock-control none --nvtx --nvtx-include "bench_target/" --csv \
  --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,l1tex__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_lookup_miss.sum,sm__warps_active.avg.pct_of_peak_sustained_active \
  python bench_coloc_multi_model.py \
  --input inputs/flame_steak_cam00_5f.pt \
  --variant ed3dgs_coloc_v8_r4_b32_m64_fp16_c6 \
  --ncu-single-launch --ncu-mode 2 --ncu-early-stop 0
```

---

## 5. 历史归档参考

- 早期单机版说明见 [archive/overview-and-usage.md](archive/overview-and-usage.md)、[archive/thor-baseline-results.md](archive/thor-baseline-results.md)。
