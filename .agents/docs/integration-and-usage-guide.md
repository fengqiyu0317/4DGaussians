# 端到端集成、参数解码与推荐 Kernel 使用指南

> 本文面向外部开发者与 Agent，说明如何将 `gsplat-ca-bench` 中的高性能 CUDA 内核直接集成到 **4DGaussians**、**E-D3DGS**（及 **Deformable-3D-Gaussians**）的端到端帧渲染管线，并提供**变体命名解码规范**、**精选高性能变体清单**以及**新增配置与测试的支持边界**。
>
> 本文不重复其他正式文档的详尽数据与底层推导，相关内容请按需跳转：
> - 仓库目录结构、数据快照与离线评测命令：[repo-overview.md](repo-overview.md)
> - 目标设备（Thor / Orin）硬件规格与路径映射：[environments.md](environments.md)
> - Rasterization 瓶颈分析与 v8 设计：[raster-analysis-and-optimization.md](raster-analysis-and-optimization.md)
> - 三模型 Deform 算子基线、融合方案与 `ncu` 归因：[deform-models-and-optimization.md](deform-models-and-optimization.md)
> - Colocation 资源守恒律、4 级优化优先级、Thor vs Orin 约束与全量实测表：[colocation-design-and-principles.md](colocation-design-and-principles.md)

---

## 1. 最小依赖与内核加载入口

外部渲染工程只需复用本仓库的 **`loader.py` + `csrc/`**（无需引入 `bench*.py`、`inputs/` 或上游训练代码）。首次调用时由 PyTorch `cpp_extension.load` 按变体名 JIT 编译并缓存；运行前需确保已配置目标架构 `TORCH_CUDA_ARCH_LIST` 与编译缓存目录（Thor 上直接 `source env.sh`，详见 [environments.md](environments.md)）。

| 加载入口（`loader.py`） | 覆盖内核范围 | 导出核心接口 |
| --- | --- | --- |
| `load_extension(variant)` | 4DGaussians Colocation（`FUSED_V8_VARIANTS`）、4DGS Solo Deform（`DEFORM_V8_VARIANTS`）、三模型共享 Raster Solo（`RASTER_V8_VARIANTS`） | `forward(raster, mlp, width, height, ...)`、`raster_forward(...)`、`mlp_forward(...)`、`resources()`、`standalone_resources()` |
| `load_deform_model_extension(variant)` | E-D3DGS Solo Deform（`ED3DGS_VARIANTS`）、D3DGS Prefix 与 Solo Deform（`D3DGS_VARIANTS`） | `forward(inputs)`、`resources()` |
| `load_coloc_extension(variant)` | E-D3DGS Colocation（`ED3DGS_COLOC_VARIANTS`）、D3DGS Colocation（`D3DGS_COLOC_VARIANTS`） | `forward(raster, deform, width, height, ...)`、`resources()`、`standalone_resources()` |

---

## 2. 变体命名规范与参数配置详解（看名知配）

本仓库所有高性能变体均采用“编译期特化宏 + 语义化变体名”设计，读者可直接从变体名称反推其线程布局、Tile 尺寸、精度与占用率策略。调度机制与硬件约束原理可结合 [colocation-design-and-principles.md](colocation-design-and-principles.md) §1 查阅。

### 2.1 变体命名语法与编译期 Token 解码

典型命名模板：
- **4DGaussians Colocation**：`fused_v8_<sched>_r<R>[_d<D>[c]]_b<B>_m<M>[_h<H>]_<prec>[_c<C>]`
- **E-D3DGS Colocation / Solo**：`ed3dgs_coloc_v8_r<R>_b<B>_m<M>_<prec>_c<C>`、`ed3dgs_fused_v8_dual_m<M>_<prec>_d<D>[c][_c<C>]`
- **D3DGS Colocation / Solo**：`d3dgs_coloc_v8_r<R>_b<B>_m<M>_d<D>c_c<C>`、`d3dgs_fused_v8_m<M>_d<D>[c]`、`d3dgs_prefix_solo`
- **共享 Raster Solo**：`raster_v8_r<R>_b<B>`

| Token | 对应编译期宏（`loader.py`） | 取值与含义 | 工程影响与选型直觉 |
| --- | --- | --- | --- |
| `<sched>` | `GSPLAT_V8_FUSED_SCHED_MODE` | `pers`（Persistent 双游标动态领 tile）vs `static`（静态 `grid=raster_tiles` 配对）；`ed3dgs_coloc` / `d3dgs_coloc` 默认统一为 Persistent | 优先选 `pers`：自动消除 Raster 像素分布不均与 Deform 错配导致的空转（详见 [colocation-design-and-principles.md](colocation-design-and-principles.md) §2） |
| `r<R>` | `RASTER_WARPS` | `r8`（8 warps = 256t）、`r4`（4 warps = 128t） | 分配给 Raster 子组的 warp 数；Raster 重选 `r8`，Deform 重或需拉高 CTA/SM 时选 `r4` |
| `d<D>[c]` | `DEFORM_WARPS` + `DEFORM_COOP_MODE` | 省略时默认 `4D`（4 warps = 128t）；`d4` = 4 warps；`d8` = 8 warps 行切分（`kRowSplit`）；`d8c` = 8 warps 列切分（`kColSplit`） | CTA 总线程数 \(=(R+D)\times 32\)。**8-warp 协同务必优先选 `d8c`**：列切分按输出通道 \(N\) 平分给 8 warps，严格保留 `4×` 寄存器级权重复用；`d8` 行切分会将复用减半 |
| `b<B>` | `RASTER_BATCH_SIZE` | `b32`（1,280 B SMEM）、`b64`（2,560 B SMEM） | Raster 每轮加载的高斯批大小。经验搭配：**`r8` 配 `b64`**（压低 barrier 同步停顿），**`r4` 配 `b32`**（保 SMEM 精简与高并发，详见 [raster-analysis-and-optimization.md](raster-analysis-and-optimization.md) §3） |
| `m<M>` | `DEFORM_TILE_ROWS` | `m16` / `m32` / `m64` | 单个 Deform tile 驻留的高斯行数 \(M\)，决定权重复用倍数（`M/16`，`m64` 达 `4×`）与 SMEM 体积（`m32` ~17.5 KB、`m64` ~34.9 KB）。Thor 上高性能变体统一选 `m64` |
| `h<H>` | `DEFORM_CHUNK_ROWS` | 可选（省略表示 `H = M`）；`h32` / `h16` | 将隐藏层 SMEM 按行分片以压缩单 CTA 共享内存，但会成倍削弱权重复用；仅在 SMEM 极端受限时考虑 |
| `<prec>` | `BACKBONE_PREC` | `fp16` / `fp32` / `bf16`（D3DGS 省略此段，默认全 MLP FP16 Tensor Core） | 决定 Backbone 与各层计算精度，**具体逐层语义见 §2.2** |
| `c<C>` | `MIN_BLOCKS` | `c2` .. `c6`（映射到 `__launch_bounds__(Threads, C)`） | 向 `ptxas` 声明每 SM 目标常驻 CTA 数 \(C\)，等价于设定每线程寄存器上限（约 \(\lfloor 65536 / (C \cdot \text{Threads})\rfloor\)）。\(C\) 越大活跃 warp 越多，但过大会引入寄存器 spill 并挤压每 SM 剩余 L1（详见 [colocation-design-and-principles.md](colocation-design-and-principles.md) §3.2） |

**快速解码示例**：
- `fused_v8_pers_r8_b64_m64_fp16_c4` → 4DGS Persistent 融合核，`8R+4D`（共 12 warps = 384t），Raster `batch=64`，Deform `M=64`（满复用 `H=64`），FP16 Backbone，`__launch_bounds__(384, 4)` 目标 4 CTA/SM（48 warps/SM）。
- `d3dgs_coloc_v8_r4_b32_m64_d8c_c3` → D3DGS Persistent 融合核，`4R+8D` 列切分（共 12 warps = 384t），Raster `batch=32`，Deform `M=64`（FP16 Tensor Core），目标 3 CTA/SM（36 warps/SM）。

### 2.2 精确的计算精度语义（`fp16` vs `fp32` 逐层说明）

不同模型与模块中 `fp16` / `fp32` 影响的**真实计算层范围**如下，避免将其误解为“整条渲染管线半精度化”：

| 模型 / 模块 | 变体标识 | 实际采用 **FP16**（`mma.sync` FP16×FP16 → **FP32 累加**）的层 | 严格保持 **FP32** 的计算与数据 | 相对参考数值误差（Thor, \(N=111{,}525\)） |
| --- | --- | --- | --- | --- |
| **Rasterization（三模型共享）** | 全部变体 | **无**（不使用 FP16） | 全部输入、椭圆裁剪、Alpha 混合、深度累加与输出 | 相对 `tensor_v7_ca` 严格 `0.00e+00`（bit-exact） |
| **4DGaussians** | `*_fp32*` | Head1（`128→128`）、Tail（`128→59`） | **Backbone（`32→128` FP32 CUDA Core `fmaf`）**、全部 bias、ReLU、5 头输出 | 相对 `tensor_v7_ca` 严格 `0.00e+00`（bit-exact） |
| **4DGaussians** | `*_fp16*` | **Backbone（`32→128`）**、Head1（`128→128`）、Tail（`128→59`） | 输入 `features [N,32]`、全部 bias、MMA 累加器、5 头输出 | 相对 `v7`：`MaxAbs ≈ 1.06e-2`，`RMSE ≈ 4.12e-5` |
| **E-D3DGS (`v8_dual`)** | `*_fp16*` | Coarse & Fine 双分支全部 MLP 线性层（Backbone + Head1 + Tail） | `base_*`、输入 `embeddings`、`frame_bias`、ReLU、Per-CTA L2 Scratch（`16 KB/CTA`）、`base + dc + df` 残差合并、`expf`/`L2-norm`/`sigmoid` 激活与 5 头输出 | 相对纯 FP32 PyTorch：`MaxAbs ≈ 1.89e-4`，`RMSE ≈ 2.49e-5` |
| **D3DGS (`v8`)** | 无后缀（默认 FP16 TC） | 8 层 `W=256` 隐藏层线性变换（含 L4 skip）与 3 头输出线性层 | **解耦 Prefix（`timenet` + 10 频 `sincosf` PE，输出打包 `[N,96]` FP16）**、全部 bias、ReLU、MMA 累加器与 3 头输出 `[d_xyz, d_rot, d_scale]` | 相对纯 FP32 PyTorch：`MaxAbs ≈ 1.01e-3`，`RMSE ≈ 6.72e-5` |

> **说明**：4DGS 的 `bf16` 变体与 `fp16` 仅在 Backbone Tensor Core 输入类型不同；在 Thor 上两者速度接近但 `fp16` RMSE 优于 `bf16` 约 `4.5×`，生产集成直接选 `fp16` 或无损 `fp32`。

### 2.3 运行期参数详解（`ext.forward(...)`）

除 [colocation-design-and-principles.md](colocation-design-and-principles.md) §1.3 所述基础参数外，多模型 Colocation 扩展（`ed3dgs_coloc_*` / `d3dgs_coloc_*`）新增了自适应早停与计数校验参数：

| 参数名 | 默认值 | 适用扩展 | 语义与推荐用法 |
| --- | --- | --- | --- |
| `blocks` | `0` | 全部 Coloc | Persistent 模式下 `0` 自动采用 `SM数 × active_ctas_per_sm`（推荐默认，即最优平台点）；非零值用于手动指定常驻 CTA 数 |
| `mode` | `2` | 全部 Coloc | `0`=壳内仅 Raster、`1`=壳内仅 Deform、**`2`=完整异构 Colocation（推理默认）**、`3`=同扩展独立核串行、`4`=仅独立 Raster、`5`=仅独立 Deform |
| `early_stop_mode` | `0` | E-D3DGS / D3DGS Coloc | 早停掩码仅在 `mode=2` 时生效。`0` 关闭早停，不启动尾核。`1`（`bit0`）允许在 Raster 队列耗尽时停止领取新的 Deform tile。`2`（`bit1`）允许在 Deform 队列耗尽时停止领取新的 Raster tile。`3` 同时启用两个方向。达到 `min_stop_tiles` 阈值并触发早停后，未领取的 tile 由同一 CUDA 流上随后执行的对应尾核处理。**仅当两路负载显著失衡且采用 `r8` 或低占用率（如 `c2`）时启用 `3`。均衡冠军配置保持 `0`。** |
| `min_stop_tiles` | `0` | E-D3DGS / D3DGS Coloc | 触发早停所需的最小剩余 tile 数；`0` 表示只要另一路已空即允许早停（尾核开销约 `6 µs`） |
| `candidate_aware` | `True` | 仅 4DGS `static` | 仅在 `static` 调度下按 tile 候选高斯数映射 Deform 工作；`pers` 模式下无作用 |
| `profile` | `False` | 全部 Coloc | 为每个 CTA 采集片上 `clock64()` 起止时间戳，返回额外 timing tensor 计算精确 `overlap%`。**正式推理务必保持 `False`** |
| `verify_counts` | `False` | E-D3DGS / D3DGS Coloc | 开启时用 `atomicAdd` 统计实际完成的 `[raster_tiles, deform_tiles]` 并在 `mode` 未执行侧填 `NaN` 防陈旧数据误判。**正式推理务必保持 `False`** |

---

## 3. 推荐调用的高性能 Kernel 变体清单

> **筛选原则**：以下**仅保留实测性能最优或与最优接近、且具明确工程适用场景的变体**；性能明显落后的探索/反例/旧基线变体（如 `tensor_v7_ca*`、`m16`/`h16`/`h32`、静态错配 `static`、`d8` 行切分、`ed3dgs_fused_v2_*`/`v8_split_*`、`d3dgs_fused_upstream_*`/`split_*` 等）不在此罗列。
>
> **参考测试条件**：NVIDIA Thor（`sm_110`, 20 SMs, CUDA `13.0`），基准场景 \(N = 111{,}525\)、`1352×1014`（5 帧中位数；4DGS 为 Eager/CUDA-Event 实测，E-D3DGS 与 D3DGS 为 CUDA Graph 实测）。完整对比与 `ncu` 指标见 [deform-models-and-optimization.md](deform-models-and-optimization.md) §5 及 [colocation-design-and-principles.md](colocation-design-and-principles.md) §2 / §6。

### 3.1 4DGaussians 推荐变体（`load_extension`）

| 推荐定位 | 变体名 | Thor 耗时 | 关键资源特征与推荐理由 |
| --- | --- | ---: | --- |
| **Colocation 首选（FP16 冠军）** | `fused_v8_pers_r8_b64_m64_fp16_c4` | **`3.448 ms`** | 40 regs / 4 CTA/SM（48 warps），相比 `mode=3` 加速 `1.206×`，FP16 最高吞吐 |
| **Colocation 备选（FP16 低占用 / Orin 优先）** | `fused_v8_pers_r8_b64_m64_fp16_c3` | `3.833 ms` | 3 CTA/SM，保留更高 L1 空间与更低寄存器压力，向 Orin（`sm_87`）迁移的首选基线 |
| **Colocation 首选（FP32 无损冠军）** | `fused_v8_pers_r8_b32_m64_fp32_c4` | **`3.954 ms`** | 相对 `v7` 严格 `0.00e+00` bit-exact，4 CTA/SM，加速 `1.190×` |
| **Colocation 备选（FP32 `4R+4D` 均衡）** | `fused_v8_pers_r4_b32_m64_fp32_c6` | `4.173 ms` | 6 CTA/SM（48 warps），在分辨率更低或 \(N\) 更大（Deform 占比升高）时优于 `r8` |
| **Solo Deform（首帧/非融合）** | `deform_v8_m64_fp16` / `deform_v8_m64_fp32` | `1.932 ms` / `2.437 ms` | 独立 Deform 最优解，用于首帧冷启动或无法跨帧重叠的场景 |

### 3.2 E-D3DGS 推荐变体（`load_coloc_extension` / `load_deform_model_extension`）

| 推荐定位 | 变体名 | 推荐运行期参数 | Thor Graph 耗时 | 关键资源特征与推荐理由 |
| --- | --- | --- | ---: | --- |
| **Colocation 首选（Thor 冠军）** | `ed3dgs_coloc_v8_r4_b32_m64_fp16_c6` | `mode=2, early_stop_mode=0` | **`4.692 ms`** | 40 regs / 6 CTA/SM（48 warps），`92.6%` 重叠率，vs `mode=3` `1.347×`、vs `r8+dual` 串行 `1.281×` |
| **Colocation 备选（5 CTA/SM）** | `ed3dgs_coloc_v8_r4_b32_m64_fp16_c5` | `mode=2, early_stop_mode=0` | `4.902 ms` | 48 regs / 5 CTA/SM（40 warps），兼顾更少 spill 与 Orin 164 KB SMEM 预算 |
| **Colocation 备选（零 Spill）** | `ed3dgs_coloc_v8_r4_b32_m64_fp16_c4` | `mode=2, early_stop_mode=0` | `5.096 ms` | 64 regs / `0 B spill` / 4 CTA/SM，L1 余量充裕，适合 L1 压力高的重遮挡视角 |
| **Colocation 备选（Raster 更重场景）** | `ed3dgs_coloc_v8_r8_b64_m64_fp16_c4` | `mode=2, early_stop_mode=3` | `5.307 ms` | 当分辨率远高于 `1352×1014`、Raster 耗时超过 Deform 时选用（务必开 `es=3` 防尾段空转） |
| **Solo Deform（首帧/非融合）** | `ed3dgs_fused_v8_dual_m64_fp16_d4_c6` | 默认（单参 `inputs`） | **`3.643 ms`** | 单核双分支 Persistent + Per-CTA L2 Scratch，78 regs / `0 B spill` / 6 CTA/SM |
| **Solo Deform 备选（8-Warp）** | `ed3dgs_fused_v8_dual_m64_fp16_d8c_c4` | 默认（单参 `inputs`） | `3.872 ms` | 8-warp 列切分 4 CTA/SM 备选，在极小 \(N\) 时可提高单 tile 并行度 |

### 3.3 Deformable-3D-Gaussians 推荐变体（`load_coloc_extension` / `load_deform_model_extension`）

| 推荐定位 | 变体名 | 推荐运行期参数 | Thor Graph 耗时 | 关键资源特征与推荐理由 |
| --- | --- | --- | ---: | --- |
| **Colocation 首选（Thor 冠军）** | `d3dgs_coloc_v8_r4_b32_m64_d8c_c3` | `mode=2, early_stop_mode=0` | **`7.615 ms`** | 56 regs / 68.9 KB SMEM / 3 CTA/SM，`98.7%` 重叠率，vs `mode=3` `1.114×` |
| **Colocation 备选（零 Spill / Orin 优先）** | `d3dgs_coloc_v8_r4_b32_m64_d8c_c2` | `mode=2, early_stop_mode=3` | `7.901 ms` | 80 regs / `0 B spill` / 2 CTA/SM；**必须配 `es=3`**，否则失衡退化至 `9.618 ms` |
| **Solo Prefix（前置必跑）** | `d3dgs_prefix_solo` | 默认（6 输入） | `0.155 ms` | FP32 `timenet` + 10 频 `sincosf` PE 打包 `[N, 96]` FP16，必须在 MLP 前独立运行 |
| **Solo Deform（非融合）** | `d3dgs_fused_v8_m64_d8c`（或 Coloc `mode=5`） | 默认 / `mode=5` | `6.128 ms` / **`5.884 ms`** | 独立 MLP；若已加载 `d3dgs_coloc_*` 扩展，直接调 `mode=5` 走 Persistent 可低至 `5.884 ms` |

### 3.4 三模型共享 Raster Solo 推荐变体（`load_extension`）

| 推荐定位 | 变体名 | Thor 耗时 | 适用场景 |
| --- | --- | ---: | --- |
| **独立光栅化首选** | `raster_v8_r8_b64` | **`2.226 ms`** | 末帧收尾或非 Colocation 管线的纯光栅化最快实现 |
| **低 SMEM / `4R` 备选** | `raster_v8_r4_b32` | `2.570 ms` | SMEM 受限或与 `4R` Colocation 做同配置对照时使用 |

---

## 4. 4DGaussians 与 E-D3DGS 端到端帧渲染集成指南

### 4.1 跨帧流水线架构（零相机位姿延迟）

动态 3DGS 的单帧前向包含 `Deform(t) → Project & Tile-Sort(t) → Raster(t)`。由于 `Deform(t+1)` 仅依赖时间戳 \(t+1\) 而**不依赖下一帧相机位姿**，端到端渲染应采用**跨帧 1 步预取流水线**：

```text
冷启动 (t=0):
  Deform_solo(t=0) ──▶ Project & Sort(t=0) ──▶ 拿到 raster_0

稳态循环 (t = 0 .. T-2):
  ┌──────────────────────────────────────────────────────────┐
  │ 单次 Coloc forward(raster_t, deform_{t+1}, W, H, mode=2) │
  │   ├─ Raster 子组渲染第 t 帧像素（使用最新位姿，零额外延迟）  │
  │   └─ Deform 子组并发计算第 t+1 帧形变（隐藏进同 SM 空隙）   │
  └──────────────────────────────────────────────────────────┘
  ──▶ 立即输出 Frame t 图像；用刚算好的 Deform(t+1) 执行 Project & Sort(t+1)

收尾 (t=T-1):
  raster_v8_r8_b64.raster_forward(raster_{T-1}, W, H)（或 Coloc 扩展 mode=4）
```

> 若使用 D3DGS，在稳态循环调用 `d3dgs_coloc` 前需先执行一次轻量 `d3dgs_prefix_solo`（`0.155 ms`）生成下一帧的 `features [N, 96]` FP16。

### 4.2 严格输入 / 输出张量契约

所有输入张量必须位于**同一 CUDA 设备且内存连续（`.contiguous()`）**，C++ 侧会严格校验 `dtype` 与 `shape`。

#### A. 共享 `raster` 输入（7 个 Tensor）与前 3 个输出

| 索引 | 名称 | Shape | Dtype | 语义 |
| --- | --- | --- | --- | --- |
| `raster[0]` | `means2d` | `[1, N, 2]` | `float32` | 投影后的 2D 屏幕坐标 |
| `raster[1]` | `conics` | `[1, N, 3]` | `float32` | 2D 协方差逆矩阵上三角 `(a, b, c)` |
| `raster[2]` | `colors` | `[1, N, 4]` | `float32` | 预评估颜色 + 深度（RGB+D，固定 4 通道） |
| `raster[3]` | `opacities` | `[1, N]` | `float32` | 激活后不透明度 |
| `raster[4]` | `tile_offsets` | `[1, ceil(H/16), ceil(W/16)]` | `int32` | 每个 `16×16` tile 在 `flatten_ids` 中的起始偏移 |
| `raster[5]` | `flatten_ids` | `[M]` | `int32` | 排序后的 tile-Gaussian 交集 ID 列表 |
| `raster[6]` | `background` | `[1, 4]` | `float32` | 背景色 + 背景深度 |

- **Raster 输出（位于返回列表 `out[0..2]`）**：
  - `out[0]`: `rendered_rgbd [1, H, W, 4]`（`float32`）
  - `out[1]`: `render_alphas [1, H, W, 1]`（`float32`）
  - `out[2]`: `last_ids [1, H, W]`（`int32`）

#### B. 4DGaussians `mlp` 输入（7 个 Tensor）与输出

权重打包逻辑可直接参考 [dump_inputs.py](../../dump_inputs.py)：

| 索引 | 名称 | Shape | Dtype | 布局要点 |
| --- | --- | --- | --- | --- |
| `mlp[0]` | `features` | `[N, 32]` | `float32` | 第 \(t+1\) 帧经时空 HexPlane 采样后的特征 |
| `mlp[1]` | `backbone_weight` | `[32, 128]` | `float32` | **注意形状为 `[in, out]`**（PyTorch `Linear.weight.t().contiguous()`） |
| `mlp[2]` | `backbone_bias` | `[128]` | `float32` | Backbone 偏置 |
| `mlp[3]` | `first_weights` | `[5, 128, 128]` | `float16` | 5 个 Head 第一层权重，顺序：`xyz, scale, rot, opacity, sh`（每头 `[out, in]`） |
| `mlp[4]` | `first_biases` | `[5, 128]` | `float32` | 5 个 Head 第一层偏置 |
| `mlp[5]` | `packed_tail_weights` | `[112, 128]` | `float16` | 5 头输出层按 16 行零填充打包：`[0:3]` xyz、`[16:19]` scale、`[32:36]` rot、`[48:49]` opacity、`[64:112]` sh |
| `mlp[6]` | `tail_biases` | `[59]` | `float32` | 5 头输出偏置按 `3+3+4+1+48` 顺序拼接 |

- **4DGS Deform 输出（位于 `out[3..7]`，或 `mlp_forward` 的 `out[0..4]`）**：`[d_xyz (N,3), d_scale (N,3), d_rot (N,4), d_opacity (N,1), d_sh (N,48)]`，全 `float32`。
- **关键区别**：4DGS 输出为**原始残差**，调用方需在外部叠加 `base` 参数并执行对应激活函数，再送入下一帧投影/排序。

#### C. E-D3DGS `deform` 输入（13 个 Tensor）与输出

权重与输入打包逻辑可直接参考 [synthetic_deform_inputs.py](../../synthetic_deform_inputs.py) 中的 `build_ed3dgs_inputs`：

| 索引 | 名称 | Shape | Dtype | 布局要点 |
| --- | --- | --- | --- | --- |
| `deform[0..4]` | `base_pts / base_scales / base_rotations / base_opacity / base_sh` | `[N,3] / [N,3] / [N,4] / [N,1] / [N,48]` | `float32` | 规范空间基准高斯属性（用于核内原位残差合并与激活） |
| `deform[5]` | `embeddings` | `[N, 32]` | `float32` | 静态每高斯嵌入 |
| `deform[6]` | `backbone_w_t_fp32` | `[2, 32, 128]` | `float32` | 第 0 维 `0=Coarse, 1=Fine`，`[in, out]` 转置布局 |
| `deform[7]` | `backbone_w_fp16` | `[2, 128, 32]` | `float16` | `0=Coarse, 1=Fine`，`[out, in]` 布局（FP16 路径实际读取此项） |
| `deform[8]` | `frame_bias` | `[2, 128]` | `float32` | **逐帧预计算**：`backbone_b + W_time @ time_emb(t+1)` |
| `deform[9]` | `first_w_fp16` | `[2, 5, 128, 128]` | `float16` | 双分支 5 头第一层权重 |
| `deform[10]` | `first_b` | `[2, 5, 128]` | `float32` | 双分支 5 头第一层偏置 |
| `deform[11]` | `packed_tail_w_fp16` | `[2, 112, 128]` | `float16` | 双分支 5 头输出层，每分支按与 4DGS 相同的 16 行对齐布局打包 |
| `deform[12]` | `tail_b_cat` | `[2, 59]` | `float32` | 双分支 5 头输出偏置拼接 |

- **E-D3DGS Deform 输出（位于 `out[3..7]`，或 `ed3dgs_fused_v8_dual_*` 的 `out[0..4]`）**：`[pts (N,3), scales (N,3), rotations (N,4), opacity (N,1), sh (N,48)]`，全 `float32`。
- **关键区别**：E-D3DGS 内核已内置完成 `base + d_coarse + d_fine` 与激活（`scales = exp`、`rotations = L2-norm`、`opacity = sigmoid`），**输出可直接送入下一帧投影/排序**，切勿在外部二次激活。
- **附加返回张量**：`ed3dgs_coloc_*` 与 `d3dgs_coloc_*` 的返回列表末尾额外附带 `out[-2]`（`timing`，`profile=False` 时为空）与 `out[-1]`（`done_tiles`，`verify_counts=False` 时为空），解包时取前 `8` 个（E-D3DGS）或前 `6` 个（D3DGS）张量即可。

#### D. D3DGS `deform` 输入（3 个 Tensor）简注

先调用 `d3dgs_prefix_solo.forward([xyz, timestamp, timenet_w0, timenet_b0, timenet_w1, timenet_b1])` 得到 `features [N, 96]`（`float16`），再将 `[features, packed_half_weights (512000, fp16), packed_biases (2058, fp32)]` 传入 `d3dgs_coloc_*` 或 `d3dgs_fused_v8_m64_d8c`，输出 `out[3..5]`（或 Solo `out[0..2]`）为 `[d_xyz (N,3), d_rot (N,4), d_scale (N,3)]`（原始残差，打包顺序见 `synthetic_deform_inputs.py:build_d3dgs_inputs`）。

### 4.3 最小可运行 Python 调用模板

```python
import torch
from loader import load_extension, load_coloc_extension

# --- 示例 1：4DGaussians 稳态跨帧渲染 ---
ext_4d = load_extension("fused_v8_pers_r8_b64_m64_fp16_c4")
with torch.no_grad():
    out = ext_4d.forward(raster_t, mlp_t_plus_1, width, height, mode=2)
    img_t, alpha_t, last_ids_t = out[0], out[1], out[2]
    d_xyz, d_scale, d_rot, d_opac, d_sh = out[3:8]  # 原始残差，外部加 base 后激活

# --- 示例 2：E-D3DGS 稳态跨帧渲染 ---
ext_ed = load_coloc_extension("ed3dgs_coloc_v8_r4_b32_m64_fp16_c6")
with torch.no_grad():
    out = ext_ed.forward(
        raster_t, deform_t_plus_1, width, height,
        blocks=0, mode=2, early_stop_mode=0, min_stop_tiles=0,
        profile=False, verify_counts=False,
    )
    img_t, alpha_t, last_ids_t = out[0], out[1], out[2]
    pts_next, scales_next, rots_next, opac_next, sh_next = out[3:8]  # 已加 base 并激活
```

### 4.4 端到端集成必读的 5 条工程边界

1. **必须处于 `torch.no_grad()` 上下文**：内核为纯推理实现，C++ 入口会检查 `!at::GradMode::is_enabled()`，否则直接抛异常。
2. **4DGS 低精度 `backbone_weight` 指针缓存**：`csrc/fused_v8_kernels.cu` 会按 `(backbone_weight.data_ptr(), device, prec)` 进程级缓存转置后的 FP16 权重；模型权重应在推理生命周期内常驻显存，切勿就地修改同一张量内容或释放后在同一地址写入新权重。
3. **CUDA Graph 捕获前必须先 Eager 预热（E-D3DGS / D3DGS）**：`PerDeviceColocWorkspace`（`csrc/include/coloc_persistent_shell.cuh`）采用高水位复用策略管理 3-slot `ctrl` 与 E-D3DGS `16 KB/CTA` FP32 `cta_scratch`，并内置 `cudaStreamIsCapturing` 保护门禁。**首次捕获 CUDA Graph 前，必须用大于等于后续最大 `blocks` 的参数先在 Eager 下执行至少 1 次 `forward()`**，否则捕获期间触发扩容会被门禁主动拦截报错。
4. **同 GPU 不可跨多 Stream 并发调用同一 Coloc 扩展**：`PerDeviceColocWorkspace` 按设备全局单例共享一份 `ctrl` 与 `cta_scratch`，同一设备上所有调用应串行排在同一 CUDA Stream 上。
5. **动态输出分配与早停默认值**：当前 PyBind11 绑定每次 `forward()` 内部通过 `torch::empty` 分配输出张量（对单流 Graph 捕获友好，但不支持外部传入预分配输出 buffer）；若上层渲染器需要完全零分配的固定地址输出槽，需自行在 `csrc/bindings_*.cpp` 增加带输出 Tensor 参数的重载。此外，在常规均衡场景下 `early_stop_mode` 请保持 `0`（仅在明确观测到单侧严重长尾且采用 `r8` 或低 `c2` 占用时开启 `3`）。

---

## 5. 新增配置与新增测试的支持边界

### 5.1 新增参数配置

| 扩展需求 | 改动范围 | 说明与限制 |
| --- | --- | --- |
| 扫描运行期参数（`blocks`、`mode`、`early_stop_mode`、`min_stop_tiles`、`candidate_aware`） | **零代码修改** | 直接通过函数参数或 CLI（如 `bench_coloc_multi_model.py --early-stop-configs ...`）传入 |
| 新增编译期组合（例如调整 `min_blocks`、切换 `r4/r8 × b32/b64 × m32/m64 × prec`） | **仅改 `loader.py` 1 行** | 在 `FUSED_V8_VARIANTS` / `ED3DGS_VARIANTS` / `D3DGS_VARIANTS` / `ED3DGS_COLOC_VARIANTS` / `D3DGS_COLOC_VARIANTS` 追加字典项即可触发自动 JIT 编译；受限于现有 C++ 模板枚举的合法域（`RasterWarps ∈ {4,8}`、`BatchSize ∈ {32,64}`、`TileRows ∈ {16,32,64}`、`DeformWarps ∈ {4,8}`、`prec ∈ {0,1,2}`） |
| 支持新模型结构、不同 MLP 宽度/层数/激活，或支持外部预分配输出 Tensor | **需修改 `csrc/`** | 须遵循 `csrc/include/fusion_contract.cuh` 的无 `__syncthreads()` 与固定命名 barrier（`bar == 3`）契约 |

### 5.2 新增测试与场景评估

**已内置开箱即用的能力**：
- **替换真实渲染场景 / 分辨率 / 帧序列**：使用 `dump_inputs.py` 从任意 `4DGaussians` checkpoint 抓取新的 `.pt` 快照，再交由 `bench.py` 或 `bench_coloc_multi_model.py --input <new.pt>` 评测；
- **扫描不同高斯数量 \(N\)**：在 `bench_deform_models.py` 中传入 `--num-gaussians <N>` 覆写 `.pt` 中的真实 \(N\)；
- **内置强校验门禁**：
  - 4DGS：`bench.py --ref-variant tensor_v7_ca` 逐头校验 MaxAbs / RMSE；
  - E-D3DGS / D3DGS Colocation：`bench_coloc_multi_model.py --verify` 自动检查 `bar == 3`、NaN 填底、`done_tiles` 精确等于 `[raster_tiles, deform_tiles]`、3 趟 CUDA Graph 复放与纯 PyTorch FP32 参考对齐；
- **一键单趟 NVTX `ncu` 采集**：`bench_deform_models.py` 与 `bench_coloc_multi_model.py` 均内置 `--ncu-single-launch`（只触发单次 `bench_target` NVTX 范围，避免多帧反复采集）。

**当前测试基础设施的已知缺口**（若外部用户需要可在此基础上补齐）：
1. **E-D3DGS / D3DGS 真实快照导出器**：目前仓库仅提供 4DGS 的 `dump_inputs.py`，E-D3DGS 与 D3DGS 的 Deform 权重/输入由 `synthetic_deform_inputs.py` 按真实 \(N\) 确定性生成；若需基于真实训练权重做视觉画质回归，需仿照 `dump_inputs.py` 新增对应 checkpoint 导出脚本。
2. **4DGS `bench.py` 的 CUDA Graph 计时开关**：`bench_deform_models.py` 与 `bench_coloc_multi_model.py` 已内置 CUDA Graph 计时，4DGS 的 `bench.py` 当前仍为 Eager CUDA Event 计时。
3. **自动化回归套件**：仓库暂无 `pytest` 一键回归脚本，新增变体后需按 [repo-overview.md](repo-overview.md) §4 手动执行 `--verify` 与性能评测。
