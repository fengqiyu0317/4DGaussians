# 多模型 Deform + Raster Colocation 架构设计与推进方案 Spec（4DGS / E-D3DGS / D3DGS）

- **状态**：Stage 1–4 已在 Thor 完成实测闭环（Stage 5 Orin `sm_87` 待接入后执行）；执行记录见 [tasks/multi-model-colocation-impl.md](../tasks/multi-model-colocation-impl.md)
- **适用仓库**：`gsplat-ca-bench`（目标设备 `thor`：`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，基于 `933f00a` 及已完成的多模型 Deform 评估工作区）
- **关联文档**：
  - [Deform + Raster Colocation 参数配置、硬件约束与优化准则](../docs/colocation-design-and-principles.md)
  - [多模型 Deform 计算流程、基线结果、瓶颈分析与优化方案](../docs/deform-models-and-optimization.md)
  - [Rasterization 基线、瓶颈分析、优化方案与实测结果](../docs/raster-analysis-and-optimization.md)
  - [跨设备环境、硬件规格与资源映射](../docs/environments.md)
  - [多模型 Deform 计算流拓展与串行/融合瓶颈评估 Spec](multi-model-deform-serial-vs-fused-eval.md)（前置已完成）

---

## 1. 背景、动机与核心硬件洞察

前置评估已完成三类 Dynamic 3DGS 模型在 Thor（`sm_110`, 20 SMs, \(N = 111{,}525\), `1352×1014`）上的独立算子（Solo）与 `ncu` 硬件画像：
- **共享 Raster v8 基线**：`raster_v8_r8_b64` 耗时 `2.226 ms`（`L1_eq = 0.937 ms-eq`, `SMEM = 2.56 KB`, `38 regs`）；`raster_v8_r4_b32` 耗时 `2.570 ms`（`L1_eq = 0.605 ms-eq`, `SMEM = 1.28 KB`, `52 regs`），均通过 `0.00e+00` bit-exact 校验。
- **4DGaussians**（`W=128`, 5 Heads, `93.6k` MACs）：v8 Fused Solo `1.932 ms`（`4D`）/ `1.731 ms`（`8D d8c`）；Colocation 实测冠军 `pers_r8_b64_m64_fp16_c4` 达 `3.448 ms`（vs 顺序 `4.158 ms` 提速 `1.206×`）。
- **E-D3DGS**（`W=128`, Coarse+Fine 双分支 5 Heads, `187.1k` MACs）：Serial `9.024 ms`（`1.79 GB` Off-L2 Miss，顶死 `200 GB/s` 带宽墙）；Fused `v2_m32` `3.911 ms`（但存在 `16.9M` SMEM Bank 冲突与 `20.5%` 低 L1 命中），`v8_split_m64_fp16_d4` `3.936 ms`（`1.77 + 1.78 + 0.465 ms`，受困于独立 merge 核的 `+84.5 MB` 残差写回税）。
- **Deformable-3D-Gaussians**（Blender `D8/W256`, `508.9k` MACs）：Serial `nocat` `10.016 ms`（`1.85 GB` Miss）+ `4.57 ms` PyTorch PE；v8 Fused `d3dgs_fused_v8_m64_d8c` 压至 `6.128 ms`（`64 regs`, `67.6 KB` SMEM, `L1/TEX = 91.0%`, `25.1 MB` Miss）+ `0.155 ms` `d3dgs_prefix_solo`。

基于上述实测画像与硬件包络分析，本 Spec 收敛以下四项关键架构洞察，指导三模型统一 Colocation 设计：

1. **前置铁律**：Serial 逐层 GEMM 路径在 \(N = 111{,}525\) 下已打死 `~200 GB/s` 片外带宽，理论下界慢于 Fused 顺序执行；D3DGS 纵向切层（`4+4` / `2+6`）未降低单核 SMEM/寄存器却新增 `+129 MB / +0.33 ms` 片外税。**多层片上融合永远是 Colocation 的前置条件**。
2. **跨模型反哺机会（`uint2` 合并加载）**：`csrc/include/deform_mlp_v8_device.cuh`（4DGS 与 E-D3DGS 共用）目前仍以两条 32-bit 访存加载 B 矩阵片段，存在 `2×` 半扇区过取（4DGS `21.81M` / E-D3DGS `46.6M` Global Load Sectors）。反哺 `deform_d3dgs_device.cuh` 已验证的 64-bit `load_16h_coalesced_pair`（`uint2` + 4-lane `__shfl_sync`）**不增加累加器寄存器**（仍保持 `N=8`），可直接压缩 4DGS 与 E-D3DGS 的 `L1_eq`。
3. **重度 Deform 下的寄存器悬崖与无竞态自适应早停判据**：
   - D3DGS `m64_d8c` 仅 `N=16` FP32 累加器即占 32 寄存器（Solo `64 regs`）。若采用 `8R+8D @ 3 CTA/SM`（`48w`），寄存器硬顶将降至 `40 regs/thr` 引发灾难性内循环 spill；改用 **`4R+8D @ 3 CTA/SM`**（`36w = 12R + 24D`）可将上限提至 **`56 regs/thr`**，同时保 `r4_b32` 零 spill（`52 regs`, `L1_eq = 0.605 ms-eq`）与 Deform 满编 `24D` warps。
   - 当 \(T_D \neq T_R\) 时，在 Persistent 融合核内引入 **3-slot 游标耗尽 + 剩余量自适应早停协议** 与共享游标 Solo 尾核，其净收益判据为：
     $$(\alpha - 1) \cdot T_{\text{tail}}^{\text{solo}} \;>\; \delta_{\text{exit}}$$
     其中 \(\alpha = T_{\text{mode=0/1}} / T_{\text{solo}}\) 为融合壳内单侧减速倍率，\(\delta_{\text{exit}}\) 为 in-flight tile 排空与尾核切换开销（Deform 尾段均匀约 `~0.10–0.15 ms`，Raster 长尾约 `~0.15–0.25 ms`）。当某一侧由全 GPU 唯一 CTA 领到 `t == total_tiles` 时直接检查另一侧未分发剩余 tile 数，仅在剩余量足够大（`>= min_stop_tiles`）时触发早停；无需手调静态切分比例 \(f\)，天然适配 CUDA Graph。
4. **Per-CTA Private L2 Scratch、Persistent 统一与单/双缓冲边界（Thor vs Orin）**：
   - **E-D3DGS `dual`**：若用 SMEM 暂存 Coarse `59-d` 残差（`+8.2 KB` → `43.0 KB`），在 Orin（`192 KB`, `132 KB` SMEM 档位）上会触发 `3 × 46.6 = 139.8 KB > 132 KB` 悬崖（剩 L1 暴跌至 `28 KB`）。改用 **FP32 Per-CTA Private L2 Scratch**（`[required_ctas, 64, 64]` FP32，`16 KB/CTA`：Thor `80–120` CTA 占 `1.28–1.92 MB` / Orin `48` CTA 占 `768 KB`，容量 \(O(P)\) 与 \(N\) 无关），并且 **融合核与 Solo / Tail 核统一采用 Persistent 网格（`P` / `P_d`）** 避免非 Persistent 核随 \(N\) 膨胀产生 L2 脏行回写；Host 侧按 `required_ctas = max(P, P_d)` 做高水位扩容缓存（不启用 Persisting L2 pin），既把 SMEM 压回 **`34.8 KB`**、保持 **FP32 零额外量化误差**，又彻底杜绝 `P_d > P` 越界写。
   - **D3DGS `buf[2]`（`67.6 KB`）**：其双缓冲用于解决层间 WAR 写后读依赖并释放累加器寄存器，而非异步预取。在 Thor（`256 KB`）上 `68.9 KB` 已稳驻 `3 CTA/SM`，若把 `buf[nxt]` 挪到 L2 会因 7 层交接增加 `+25M` Global Load+Store Sectors（`+35%` L1/TEX 压力），若改成寄存器暂存原地单缓冲又会撞穿 `56 regs` 触发 spill——因此 **Thor 上坚定保留纯 SMEM `buf[2]`**；而 **Orin（`192 KB`）** 上 `69.9 KB` 会跌入 `2 CTA/SM (24w)` 悬崖，留待 Orin 接入阶段将 **`M=64` 单缓冲 SMEM (`35.1 KB`) + Per-CTA L2 (`32 KB/CTA`, `1.5 MB`)** 与 **`M=32` 纯 SMEM 原地单缓冲 (`16.9 KB`)** 作为专属适配方案实测对比。

---

## 2. 目标、非目标与确认边界

### 2.1 已确认设计约束（Confirmed）
- **统一 3-slot 自适应早停协议与默认行为**：在 Persistent Colocation 外壳中采用 **3-`int` 控制槽（`raster_cursor`, `deform_cursor`, 2-bit `stop_mask`）**，取消 `done_ctas` 退出计数器与 `stop_cta_threshold`。当某一侧由全 GPU 唯一 CTA 领到 `t == total_tiles` 时，用 `ld.global.acquire.gpu.b32` 检查另一侧剩余未分发 tile 数，仅当 `>= min_stop_tiles` 时执行 `atomicOr` 置位对应方向停止 bit，并将剩余负载无缝交由同 Stream 的 Persistent Solo 尾核接管；全程**零 Host-Device 同步、兼容 CUDA Graph**。**所有新核默认 `early_stop_mode = 0`（关闭早停，Full-N 不断流）**，评测阶段通过显式传参开启 `1 / 2 / 3` 做对比。
- **`deform_mlp_v8` 64-bit `uint2` 加载反哺（仅做 4DGS 快速冒烟回归，不重测性能）**：在 `csrc/include/deform_mlp_v8_device.cuh` 中反哺 `load_16h_coalesced_pair`（`uint2` + 4-lane `__shfl_sync`），保持对 4DGS 编译接口完全兼容。修改完成后对现有 4DGS 跑一次**快速编译 + `bar == 3` + 单帧数值冒烟回归**以防静默破坏，但**本轮不重测 4DGS 性能或刷新 4DGS 历史基线**，直接服务于 E-D3DGS `v8_dual`。
- **E-D3DGS 评测范围、Persistent 统一与高水位 `cta_scratch`**：本轮**先只实现并评测 `ed3dgs_dual_v8`**（不做升级版 `v8_split` 对比）；其融合核与 Solo / Tail 核统一采用 Persistent 网格（`P` / `P_d`）；Coarse 59 维残差采用 **FP32** 保存在 **Per-CTA Private L2 Scratch**（`16 KB/CTA`）中，Host 侧按每卡高水位缓存初次即按 `max(P_default, P_d_default, required_ctas)` 一次分配（不启用 Persisting L2 pin），并在任何扩容替换前检查 `cudaStreamIsCapturing(stream)`（捕获态禁止重分配，直接 `TORCH_CHECK` 报错），确保零额外量化误差、零越界风险、CUDA Graph 地址固定且 SMEM 维持 `34.8 KB`。
- **Workspace 与 CUDA Graph 生命周期边界**：默认每卡 workspace（`ctrl` + `cta_scratch`）须满足三条边界：(1) CUDA Graph 捕获前完成编译、资源查询与至少一次预热扩容；(2) Graph 存活期间保持 workspace 地址与容量不变（不触发更大 `blocks` 的二次扩容）；(3) 同一默认 workspace 仅支持同设备串行调用，并发多 Stream 调用需独立 workspace（本阶段不实现并发池）。
- **D3DGS Thor 底座与评测口径**：保留全 8 层紧凑 `d3dgs_fused_v8_m64_d8c`（`67.6 KB` 纯 SMEM Ping-Pong 双缓冲）与 `raster_v8_r4_b32` 搭配 **`4R+8D @ c3`** + 可选早停开关（默认关闭）；不在 Thor 上将 D3DGS 的 `buf[nxt]` 移至 L2。明确 D3DGS 核心评测口径为 **MLP + Raster**（与 4DGS / E-D3DGS 对齐，`d3dgs_prefix_solo` `0.155 ms` 单独附注）。
- **极简评测与校验口径**：**不测 Frame \(t\) 出图时间**，只关注 Solo 与 Colocation（含早停尾核）的**整段总耗时**（CUDA Graph 测 `mode = 0..5` 及早停配置；Kernel 1 与尾核耗时拆分直接通过 `ncu` 获取）。不加 Kernel 1 与尾核之间的 `cudaEventRecord`，也不在尾核增加 `clock64()` / `assignments[P_d, 4]` 埋点；校验统一采用**运行前输出张量 `fill_(NaN)`** + Raster `0.00e+00` bit-exact / Deform FP32 误差门禁 + 校验模式可选传入 2-`int` `done_tiles` 验和（正式测时传 `nullptr` 零开销）。
- **Fusion-Ready 契约**：所有参与 Colocation 的设备函数严格遵守 `csrc/include/fusion_contract.cuh`（`kRasterBarId = 1`、`kDeformBarId = 2`、严禁 `__syncthreads()`、全核 `bar == 3`）。
- **跨设备接口前瞻**：`cta_scratch` 按实际 `max(P, P_d)` 动态高水位缓存分配（禁止硬编码 CTA 数），保持 `M ∈ {32, 64}` 与 `__launch_bounds__` 档位（`c3..c6`）可模板化，为后续 Orin 接入零重构铺路。

### 2.2 实现架构约定
1. **文件隔离**：新建 `csrc/ed3dgs_coloc_v8_kernels.cu` 与 `csrc/d3dgs_coloc_v8_kernels.cu`（及对应轻量 pybind 绑定），复用现有 `csrc/include/{fusion_contract,raster_b32_device,deform_mlp_v8_device,deform_ed3dgs_device,deform_d3dgs_device}.cuh`，**不直接改写已冻结验证的 4DGS `csrc/fused_v8_kernels.cu`**。

### 2.3 非目标（Non-Goals）
- 本阶段**不重测 4DGS 性能基线**，也不修改 4DGS `csrc/fused_v8_kernels.cu`（仅在 Stage 1 修改公共头文件后对现有 4DGS 执行快速编译 + `bar == 3` + 单帧数值冒烟回归）。
- 本阶段**不测 Frame \(t\) 出图时间**，不在 Kernel 1 与尾核之间插入 `cudaEventRecord`，也不在尾核中埋设 `clock64()` / `assignments[P_d, 4]`。
- 本阶段**不实现**同设备多 Stream 并发独立 workspace 池（默认每卡 workspace 仅限串行调用）。
- 本阶段**不实现或评测** E-D3DGS 升级版 `v8_split` Colocation（仅测 `v8_dual`；若 `v8_dual` 实测暴露显著权重 L1 抖动再另行评估）。
- 本阶段**不实现**同 CTA 动态 Warp 角色切换（DWRS，例如 `4R+4D → 8D`）；先以 Full-N 与早停 + Solo 尾核拿到清晰基线与 \(\alpha\) 归因，再决定是否立项 DWRS。
- 本阶段**不实现** E-D3DGS 16-bit（FP16）residual 压缩内核；仅预留离线 PyTorch 误差评估脚本钩子，待实测 L2 带宽或 Orin `4 MB` L2 出现压力后再评估。
- 本阶段**不修改** `inputs/flame_steak_cam00_5f.pt`、`csrc/mixed_tensor_v7_ca.cu` 或上游 Serial 基线语义。
- 本阶段**不在 Orin 设备上实际编译或运行**（Orin 尚未接入），Orin 专属的单缓冲适配留待 Stage 5。

---

## 3. 核心架构与技术设计

### 3.1 统一 Persistent 3-Slot 无竞态早停外壳与共享游标尾核协议

#### 3.1.1 全局控制槽（Device 侧缓存，零 Host 同步）
Persistent 控制缓冲精简为 **3 个 `int32` 元素**（每卡缓存一份）：
- `ctrl[0]`：`raster_cursor`（Raster 下一个待领 tile 索引）
- `ctrl[1]`：`deform_cursor`（Deform 下一个待领 tile 索引）
- `ctrl[2]`：`stop_mask`（2-bit 方向早停掩码：bit 0 (`1`) = 停 Deform，bit 1 (`2`) = 停 Raster）

每次执行前在同一 CUDA Stream 上执行一次 `cudaMemsetAsync(ctrl, 0, 3 * sizeof(int), stream)`；**Kernel 1 与尾核之间严禁清零**。所有跨 SM 对控制槽的读取统一封装为 PTX `load_ctrl_acquire`（`ld.global.acquire.gpu.b32`，带 `"memory"` clobber），从根源消除编译器循环外提、跨侧计数污染、TOCTOU、方向错杀与弱内存序问题。

#### 3.1.2 运行期早停参数定义
- **`early_stop_mode`**（`int`，**默认 `0` 关闭**，评测可自由切换）：
  - `0`：关闭早停（Full-N Persistent 不断流，不追发尾核）；
  - `1`：仅 **Raster 耗尽时按需早停 Deform**（同 Stream 追发 Persistent `solo_deform_tail`）——**D3DGS 与 E-D3DGS `dual` 主模式**；
  - `2`：仅 **Deform 耗尽时按需早停 Raster**（同 Stream 追发 Persistent `solo_raster_tail`）；
  - `3`：双向自适应早停（任意一侧耗尽且另一侧剩余量达阈值时只置位对侧停止 bit，同 Stream 无条件依次追发 `solo_raster_tail` 与 `solo_deform_tail`）。
- **`min_stop_tiles`**（`int`，默认 `0`；评测按需扫描）：
  - 当先耗尽一侧由全 GPU **唯一** CTA 领到 `t == total_tiles` 时，检查另一侧尚未分发的剩余 tile 数 `remaining = other_tiles - load_ctrl_acquire(&ctrl[other])`：
    - 仅当 `remaining >= min_stop_tiles` 时执行一次 `atomicOr(&ctrl[2], bit)` 触发对侧早停；
    - 否则不置位停止 bit，对侧留在核内自然跑完，同 Stream 尾核进入主循环后由组内 leader（`tid == 0`）判定游标 `>= total_tiles` 并经 subgroup barrier 全组一致退出（约 `3–5 µs`）。
  - 特殊值语义：**`0` 表示无条件早停**（只要唯一 CTA 触达 `total_tiles` 且对侧尚未分完即置位），**`INT_MAX` 表示关闭早停触发**，正整数（如 `other_tiles / 2`）用于自适应过滤剩余量过小、切核得不偿失的尾段。

#### 3.1.3 核心执行伪代码

```cpp
__device__ __forceinline__ int load_ctrl_acquire(const int* addr) {
    int val;
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];"
                 : "=r"(val)
                 : "l"(addr)
                 : "memory");
    return val;
}

// === Kernel 1: Persistent Colocated Kernel ===
// Raster subgroup (tid < kRasterThreads):
while (true) {
    if (tid == 0) {
        const int stopped = (early_stop_mode & 2) ? (load_ctrl_acquire(&ctrl[2]) & 2) : 0;
        const int t = stopped ? (raster_tiles + 1) : atomicAdd(&ctrl[0], 1);
        shared_raster_tile = t;
        if (!stopped && t == raster_tiles && (early_stop_mode & 1)) {
            const int rem_d = deform_tiles - load_ctrl_acquire(&ctrl[1]);
            if (rem_d >= min_stop_tiles) {
                atomicOr(&ctrl[2], 1);  // bit 0: stop Deform only
            }
        }
    }
    RasterSync::sync();
    if (shared_raster_tile >= raster_tiles) break;
    raster_tile_device<kRasterWarps, kRasterBatchSize>(raster, raster_scratch, shared_raster_tile, tid);
    if (done_tiles && tid == 0) atomicAdd(&done_tiles[0], 1);  // nullptr during timing
    RasterSync::sync();
}

// Deform subgroup (d_tid = tid - kRasterThreads):
while (true) {
    if (d_tid == 0) {
        const int stopped = (early_stop_mode & 1) ? (load_ctrl_acquire(&ctrl[2]) & 1) : 0;
        const int t = stopped ? (deform_tiles + 1) : atomicAdd(&ctrl[1], 1);
        shared_deform_tile = t;
        if (!stopped && t == deform_tiles && (early_stop_mode & 2)) {
            const int rem_r = raster_tiles - load_ctrl_acquire(&ctrl[0]);
            if (rem_r >= min_stop_tiles) {
                atomicOr(&ctrl[2], 2);  // bit 1: stop Raster only
            }
        }
    }
    DeformSync::sync();
    if (shared_deform_tile >= deform_tiles) break;
    deform_tile_device(...);  // ends with DeformSync::sync()
    if (done_tiles && d_tid == 0) atomicAdd(&done_tiles[1], 1);  // nullptr during timing
}

// === Persistent Solo Tail Kernel (zero clock64 / assignments overhead) ===
// Example: solo_deform_tail<<<P_d, kSoloDeformThreads, 0, stream>>>(..., &ctrl[1], done_tiles);
// IMPORTANT: Never do per-thread early return on mutable cursor before barrier (would deadlock bar.sync).
while (true) {
    if (tid == 0) {
        const int cur = load_ctrl_acquire(&ctrl[1]);
        shared_tile = (cur >= deform_tiles) ? deform_tiles : atomicAdd(&ctrl[1], 1);
    }
    DeformSync::sync();
    if (shared_tile >= deform_tiles) break;
    deform_tile_device(...);
    if (done_tiles && tid == 0) atomicAdd(&done_tiles[1], 1);  // nullptr during timing
}

// === Host Enqueue (Same CUDA Stream, CUDA Graph Friendly, No Mid-Stream cudaEventRecord) ===
// For E-D3DGS dual: ensure per-device high-water-mark cta_scratch >= max(P_default, P_d_default, P, P_d)
// before launch, and TORCH_CHECK(!capturing) before any cache reallocation.
cudaMemsetAsync(ctrl, 0, 3 * sizeof(int), stream);
launch_coloc_persistent<<<P, kFusedThreads, 0, stream>>>(..., ctrl, early_stop_mode, min_stop_tiles, done_tiles);
if (early_stop_mode & 2) launch_solo_raster_tail<<<P_r, kSoloRasterThreads, 0, stream>>>(..., &ctrl[0], done_tiles);
if (early_stop_mode & 1) launch_solo_deform_tail<<<P_d, kSoloDeformThreads, 0, stream>>>(..., &ctrl[1], done_tiles);
```

> **协议不变式**：
> 1. `t = stopped ? (total_tiles + 1) : atomicAdd(...)` 保证被早停跳过时**不消耗对侧游标**，且全 GPU 仅当未早停且恰好拿到 `t == total_tiles` 的唯一 CTA 才触发一次剩余量判定；
> 2. 2-bit `stop_mask` 保证 Raster 耗尽只能停 Deform（bit 0）、Deform 耗尽只能停 Raster（bit 1），彻底消除方向错杀与退出计数污染；
> 3. **尾核全组一致退出**：禁止在 subgroup barrier 前由各线程独立读取可变游标并提前 `return`（临近尾段会导致同 CTA 内不同 warp 读到不同结果从而引发 `bar.sync` 硬件死锁）；统一由组内 leader（`tid == 0`）读取/领取并写入 `shared_tile`，经 subgroup barrier 后全组一致退出或计算（空尾核仍仅约 `3–5 µs`）。

---

### 3.2 `deform_mlp_v8` 64-bit 加载反哺与 E-D3DGS `v8_dual`（FP32 Per-CTA L2 Scratch）

1. **64-bit `uint2` 合并加载反哺（`csrc/include/deform_mlp_v8_device.cuh`）**：
   - 将 Backbone（低精度 WMMA 路径，`K=32` 8B 对齐）、Head1（`K=128` 8B 对齐）与 Tail（`K=128` 8B 对齐）中原有的两条 32-bit B 片段加载（`b0`, `b1`）替换为 `load_16h_coalesced_pair`（单条 64-bit `uint2` + 4-lane `__shfl_sync`）。
   - **寄存器不变量**：保持 `N=8` 单列步进与 `16` 个 FP32 累加器，完全兼容 `40 regs/thr`（`8R+4D c4`）约束；仅当单独评测 Solo 时再按需评估 `N=16` 开关。
2. **E-D3DGS `v8_dual` 设备函数（`csrc/include/deform_ed3dgs_device.cuh`）**：
   - **Persistent 网格统一、高水位 `cta_scratch` 与 Graph 生命周期**：`ed3dgs_dual_v8` 的融合核、Solo 核（`mode=5`）与早停尾核（`solo_deform_tail`）**统一采用 Persistent 网格**（`P` / `P_d`），避免非 Persistent 核随 \(N\) 膨胀产生 L2 脏行回写。Host 侧每卡维护一份**高水位扩容缓冲**：首次分配即按 `max(P_default, P_d_default, required_ctas)` 一次到位（避免默认 `blocks=0` 在 `mode=0..5` 与 `early_stop_mode=0..3` 间切换时发生二次扩容；不启用 Persisting L2 pin），任何后续按需扩容前必须检查 `cudaStreamIsCapturing(stream)` 并在捕获态直接 `TORCH_CHECK` 报错；CUDA Graph 捕获前完成编译/资源查询/预热扩容，Graph 存活期间保持 workspace 地址与容量不变，默认 workspace 仅限同设备串行调用。缓冲形状为 `[allocated_ctas, TileRows, 64]` FP32（`M=64` 时单 CTA 占 `64 × 64 × 4 B = 16 KB`；Thor `P=80 / P_d=120` 占 `1.28–1.92 MB / 32 MB`，Orin `P=48` 占 `768 KB / 4 MB`）。每行 64 个 float 按头定址：`xyz [0..2]`, `scale [4..6]`, `rot [8..11]`, `opac [12]`, `sh [16..63]`（确保 `sh` 16-byte 对齐，支持 `float2/float4` 读写）。
   - **调整传参方式消除 Local Stack（优先于编译期展开）**：针对前置 `v8_split` 因普通值参 + 运行时 `head` 索引指针数组导致整份 `DeformMlpV8Params`（`112 B`）压入 local stack 的问题，优先通过 `const __grid_constant__` 修饰内核参数（或 CTA 入口拷贝至 `__shared__` 副本 / `switch(head)` 静态取址）直接消零 local stack，**默认保持运行时 `head = 0..4` 循环，不强制编译期全展开**；在 Stage 2 实测分析运行时 `tail` 尾写回多分支对寄存器与延迟的影响后，仅当确认存在明显寄存器抬升或性能退化时，再按需仅对轻量 `tail` 评估编译期 `HeadIdx` 展开。
   - **Pass 1（Coarse）**：复用 `deform_mlp_v8` 单分支逻辑（SMEM 仍为 **`34.8 KB`**），尾写回通过轻量模板参数 `LocalScratchOut=true` 按局部行 `r_local ∈ [0, 63]` 写入 `cta_scratch + blockIdx.x * 64 * 64`，随后同步。
   - **Pass 2（Fine + 原地融合激活）**：复用同一块 `DeformScratchV8`（`34.8 KB`）计算 Fine 分支；在 Tail 写回阶段读取 `cta_scratch` 中的 Coarse FP32 残差与全局 `base_*` 参数，原位完成：
     - `head 0 (xyz)`：`base_xyz + dx_c + dx_f`；
     - `head 1 (scale)`：`expf(base_s + ds_c + ds_f)`；
     - `head 2 (rot, 4 维)`：`m16n8k16` 中 `(col 0, 1)`（`lane % 4 == 0`）与 `(col 2, 3)`（`lane % 4 == 1`）恰好落在同一 warp 同 `group` 的相邻 lane（`lane` 与 `lane ^ 1`）。实现时须保证 **`warp 0` 全部 32 lanes 无条件参与 `__shfl_xor_sync(0xffffffff, sum_sq, 1)`**（不可置于 `if (col0 < width)` 或 `if (r0 < rows)` 分支内，且对 `r0` 与 `r1 = r0 + 8` 各执行一次），归一化系数沿用参考核的 **`1.0f / fmaxf(sqrtf(sum_sq), 1e-12f)`**（零额外 SMEM、零额外 barrier、对齐精度与近零保护）；
     - `head 3 (opac)`：`1.0f / (1.0f + expf(-(base_o + do_c + do_f)))`；
     - `head 4 (sh, 48 维)`：`float2` 合并写出 `base_sh + dsh_c + dsh_f`。
   - **精度演进预留**：本阶段严格使用 FP32 L2 Scratch；若后续 Orin 实测发现 `768 KB` L2 占用过高，再另行执行离线 PyTorch 截断测试评估 FP16（重点核验 `d_scale` 经 `exp` 后误差，兜底方案为 11 维几何 FP32 + 48 维 SH FP16）。

---

### 3.3 三模型 Colocation 配置与跨设备映射矩阵

| 模型 | Deform 底座 | Raster 底座 | 融合 SMEM (含 1KB) | **Thor (`sm_110`, `256 KB`) 候选扫描** | **Orin (`sm_87`, `192 KB`, `16 bar`) 预留映射** | `early_stop_mode` 策略 |
| --- | --- | --- | :---: | --- | --- | --- |
| **4DGaussians**（本轮仅快速冒烟回归，不重测性能） | `deform_mlp_v8` (`M=64` + `uint2`) | `r8_b64` | `38.4 KB` | 沿用既有 `8R+4D c4` 结论（Stage 1 后仅跑编译 + `bar==3` + 单帧数值冒烟） | `8R+4D c3` (`36w`, `56r`, `0` spill, `60 KB` L1) | 默认 `0` |
| **E-D3DGS**（本轮只测 `dual`） | `ed3dgs_dual_v8`（`M=64` + `uint2` + Persistent 统一 + FP32 L2 `16 KB/CTA`） | `r8_b64` / `r4_b32` | `38.4 KB` / `37.1 KB` | PK：**`8R+4D c4`** (`48w`, `92 KB` L1) vs **`4R+4D c4/c5/c6`**（补 `c4` `32w/64r` 低 spill 对照点，`r4_b32` `L1_eq=0.605`） | **`8R+4D c3`** (`115.2 KB ≤ 132 KB`, `60 KB` L1, `768 KB` L2) | **默认 `0`**；对比 `1` / `3`（扫描 `min_stop_tiles`） |
| **Deformable-3D-Gaussians**（核心口径 **MLP + Raster**；`prefix` `0.155 ms` 单独附注） | `d3dgs_fused_v8_m64_d8c`（`67.6 KB` 纯 SMEM `buf[2]`） | **`r4_b32`** (`1.28 KB`, `52r`, `L1_eq=0.605`) | **`69.9 KB`** | **`4R+8D c3`** (`36w = 12R+24D`, `56r`, `45 KB` L1)；对照 `4R+8D c2` (`24w`, `64r` 测 spill 敏感度) | Stage 5 专属 PK：① `M=64` 单缓冲 (`35.1 KB`) + L2 (`1.5 MB`) @ `c3`；② `M=32` 纯 SMEM 原地单缓冲 (`16.9 KB`) | **默认 `0`**；对比 `1`（扫描 `min_stop_tiles`，如 `0` vs `deform_tiles/2`） |

---

## 4. 涉及模块、符号与接口约束

| 文件路径（相对项目根） | 变更类型 | 职责与核心符号 |
| --- | :---: | --- |
| `csrc/include/deform_mlp_v8_device.cuh` | 修改 | 反哺 `load_16h_coalesced_pair`（`uint2` + 4-lane shuffle）；扩展 `deform_tail_direct_reused_v8` 支持 `LocalScratchOut`（Coarse 写 `cta_scratch`）与 `ResidualActivateEpilogue`（Fine 读 `cta_scratch` + `base_*` 原地激活），默认沿用运行时 `head` 接口（按需再在 Stage 2 评估 `tail` 编译期分派） |
| `csrc/include/deform_ed3dgs_device.cuh` | 修改 | 新增 `Ed3dgsDualV8Params` 与 `ed3dgs_dual_v8_tile_device<TileRows, Prec, DeformWarps, CoopMode>`（通过 `const __grid_constant__` / `__shared__` 传参消除 local stack、默认运行时 `head=0..4` 循环、复用 `DeformScratchV8`、严格 `bar == 3`）；导出 Persistent Solo 入口供 `deform_models_kernels.cu` 与新 Coloc 核共用 |
| `csrc/include/deform_d3dgs_device.cuh` | 轻改 | 保持现有 `d3dgs_v8_tile_device` 核体不变，确保单 tile 设备函数可无额外包装直接挂入 Persistent 融合核与游标 Solo 尾核 |
| `csrc/include/coloc_persistent_shell.cuh`（新增） | 新增 | 抽离公共 3-`int` 控制槽、`load_ctrl_acquire`（PTX `ld.global.acquire.gpu.b32`）与 2-bit `stop_mask` 无竞态自适应早停辅助函数，供 E-D3DGS 与 D3DGS Colocation 复用 |
| `csrc/ed3dgs_coloc_v8_kernels.cu` + `csrc/bindings_ed3dgs_coloc.cpp` | 新增 | E-D3DGS `dual` Colocation 融合核（`mode ∈ {0..5}`、`early_stop_mode`、`min_stop_tiles`、`blocks`、`profile`、可选校验 2-`int` `done_tiles`）、统一 Persistent Solo/Tail 核、`cta_scratch` 按 `max(P, P_d)` 每卡高水位扩容缓存、`resources()` / `standalone_resources()` |
| `csrc/d3dgs_coloc_v8_kernels.cu` + `csrc/bindings_d3dgs_coloc.cpp` | 新增 | D3DGS `m64_d8c` + `r4_b32` (`4R+8D`) Colocation 融合核、3-slot 早停与 Persistent 共享游标尾核、资源查询接口 |
| `loader.py` | 修改 | 注册 `ed3dgs_coloc_v8_*` 与 `d3dgs_coloc_v8_*` JIT 编译变体（含 `ptxas -v` 资源打印友好宏） |
| `bench_coloc_multi_model.py`（或扩展 `bench_deform_models.py`） | 新增/修改 | 统一加载 `inputs/flame_steak_cam00_5f.pt`（Raster）+ 确定性合成 Deform 输入（同 \(N = 111{,}525\)），支持 `mode=0..5` 与 `early_stop_mode / min_stop_tiles` CUDA Graph 整段总耗时评测（不测 Frame \(t\) 出图时间，无跨核 `cudaEventRecord` 及尾核埋点）；校验态支持输出 `fill_(NaN)` + FP32 误差门禁 + 2-`int` `done_tiles` 验和；D3DGS 核心口径为 MLP + Raster（单独附注 `prefix`） |

**接口硬约束**：
- 所有新 Colocation 扩展暴露一致的 Python `forward` 关键参数：`(raster_args, deform_args, blocks=0, mode=2, early_stop_mode=0, min_stop_tiles=0, profile=False, verify_counts=False)`（其中 `verify_counts=False` 时向核内 `done_tiles` 传 `nullptr`，零计时开销；`profile=True` 仅记录融合核内部 `clock64()`，不在尾核埋点）；
- `mode` 语义与 4DGS 保持严格一致：`0` 壳内仅 Raster、`1` 壳内仅 Deform（用于精确测量壳内惩罚率 \(\alpha = T_{\text{mode=1}} / T_{\text{mode=5}}\)）、`2` 完整融合（含早停尾核）、`3` 独立核串行、`4` 独立 Raster、`5` 独立 Persistent Deform。

---

## 5. 分阶段推进路线图（小步迭代、每步独立验证）

### Stage 1：`deform_mlp_v8` 64-bit `uint2` 反哺 + 4DGS 快速冒烟回归
- **工作内容**：在 `deform_mlp_v8_device.cuh` 中将 32-bit B 加载替换为 `load_16h_coalesced_pair`（不增累加器寄存器），同时扩展尾写回支持 `LocalScratchOut` 与 `ResidualActivateEpilogue`（默认保持运行时 `head` 接口、不做编译期 `head` 展开），保持对 4DGS 调用接口的向后兼容。
- **独立验证**：
  - 对现有 4DGS 代表变体（如 `pers_r8_b64_m64_fp16_c4`）执行一次快速编译 + `ptxas -v` 核验 `bar == 3` + 单帧数值冒烟校验，确保零回归（不刷新 4DGS 性能基线）。

### Stage 2：`ed3dgs_dual_v8` Persistent Solo（FP32 Per-CTA L2 Scratch + 融合激活）验证
- **工作内容**：实现 `ed3dgs_dual_v8_tile_device`（优先通过 `const __grid_constant__` / `__shared__` 传参消除 local stack、默认保持运行时 `head=0..4` 循环；Coarse → `16 KB/CTA` FP32 L2 Scratch → Fine + 融合激活，`head 2` 满足全 32 lanes `__shfl_xor_sync` 与 `1.0f / fmaxf(sqrtf(sum_sq), 1e-12f)`）并以 Persistent 网格挂入 Solo 评测入口。
- **独立验证**：
  - `ptxas -v` 核验与 `tail` 尾写回影响分析：核验 `SMEM == 34.8 KB`、`bar <= 3`，确认调整传参后 local stack 压回 `0 B`（或极低可控），并分析运行时 `tail` 尾写回多分支对寄存器占用、spill 与延迟的影响，按实测结果决定是否仅对 `tail` 补充编译期 `HeadIdx` 展开；
  - 输出 `fill_(NaN)` 后数值精度对标 `ed3dgs_serial_prefix_fp32`（与 `v8_split` 一致量级：`MaxAbs <= 2.5e-4, RMSE <= 3.0e-5`，重点单独打印 `scales` 与 `rotations` 误差）；
  - CUDA Graph Solo 延迟对比 `v2_m32`（`3.911 ms`）与 `v8_split`（`3.936 ms`），并采 1 组 `ncu` 确认 `Off-L2 Miss ~64 MB`、`Global Load Sectors` 较 `v8_split` 显著下降、`SMEM Bank Conflicts` 近零。

### Stage 3：统一 3-Slot 早停外壳 + E-D3DGS `dual` Colocation 实测与调优
- **工作内容**：落地 `coloc_persistent_shell.cuh` 与 `ed3dgs_coloc_v8_kernels.cu`（含 `max(P, P_d)` 高水位 `cta_scratch` 缓存），编译并评测 `ed3dgs_dual_v8` 的 `8R+4D (r8_b64) c4` 与 **`4R+4D (r4_b32) c4/c5/c6`**（补 `c4` 低 spill 对照点；默认 `early_stop_mode=0`，并显式扫描 `1 / 3` 与 `min_stop_tiles`）。
- **独立验证**：
  - 校验模式（运行前输出 `fill_(NaN)` + 2-`int` `done_tiles` 验和）下验证 `early_stop_mode ∈ {0, 1, 2, 3}` 输出与 `mode=3` 严格一致（无 NaN 残留、Raster `0.00e+00` bit-exact、Deform 误差同 Stage 2），且可在 CUDA Graph 内零同步稳定重复运行；
  - 用 `mode=0/1/2/3/4/5` 测出实测壳内惩罚率 \(\alpha\)、CUDA Graph 整段总耗时（`early_stop_mode=0 vs 1/3`），并通过 `ncu` 读取 Kernel 1 与尾核拆分耗时及关键 5 指标。

### Stage 4：D3DGS Colocation（`4R+8D c3` + 早停）实现、\(\alpha\) 量化与 `ncu` 归因
- **工作内容**：复用 `coloc_persistent_shell.cuh` 封装 `d3dgs_coloc_v8_kernels.cu`，接入 `d3dgs_fused_v8_m64_d8c` + `r4_b32`（`4R+8D c3`，辅以 `c2` 测 `56 vs 64 regs` 敏感度）；核心评测口径明确为 **MLP + Raster**（报告中单独附注 `d3dgs_prefix_solo` `0.155 ms`）。
- **独立验证**：
  - `ptxas -v` 核验：`bar == 3`、`SMEM ≈ 68.9 KB`、`Regs == 56`（`c3`）并记录实际 spill 字节数；
  - 实测 `mode=1` vs `mode=5` 精确量化 `56 regs` 惩罚率 \(\alpha\)；
  - 对比 `early_stop_mode = 0`（Full-N）与 `1`（扫描 `min_stop_tiles`，如 `0` vs `deform_tiles / 2`）的 CUDA Graph 整段总耗时、融合核 `clock64()` 重叠率与 `ncu` 拆分耗时/归因；
  - 输出 `fill_(NaN)` + 2-`int` `done_tiles` 验和 + Raster `0.00e+00` bit-exact 与 D3DGS `MaxAbs <= 9.0e-4, RMSE <= 1.6e-4`。

### Stage 5（延期 — Orin `sm_87` 接入后执行）
- 拷贝只读 `inputs/flame_steak_cam00_5f.pt`，在 Orin 上复测三模型 `c3` 档位；
- 实测 E-D3DGS `v8_dual`（FP32 vs FP16 L2 Scratch，先做离线精度验证）vs `v8_split` 在 `4 MB` L2 下的表现；
- 实测 D3DGS Orin 专属单缓冲候选（`M=64` 单缓冲 SMEM `35.1 KB` + Per-CTA L2 `1.5 MB` vs `M=32` 纯 SMEM 原地单缓冲 `16.9 KB`）。

---

## 6. 执行环境、资源依赖与验收标准

### 6.1 执行环境与测量纪律
- **设备与路径**：`thor`（`sm_110`, 20 SMs, CUDA `13.0`, 未锁频），`/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench`，激活 `source env.sh`。
- **只读输入资产**：`inputs/flame_steak_cam00_5f.pt`（5 帧，\(N = 111{,}525\)，`1352×1014`）；Deform 输入由 `synthetic_deform_inputs.py` 按 `seed=42` 与真实快照 \(N\) 自动对齐生成。
- **计时与剖析口径**：运行前 `nvidia-smi` 确认 GPU 空闲；统一 `warmup=10, iters=50` 取中位数（以 CUDA Graph 整段总耗时为主口径，不测 Frame \(t\) 出图时间，不在 Kernel 1 与尾核间插 `cudaEventRecord`）；`ncu --clock-control none` 采集 frame `000`（用于 Kernel 1 / 尾核拆分耗时与硬件归因），以 `lts__t_sectors_lookup_miss.sum × 32 B` 统计片外 LPDDR5X 流量。

### 6.2 验收标准（Acceptance Criteria）
1. **编译与硬件资源门禁**：
   - 全部新增/修改融合核通过 `ptxas -v` 检查，严格满足 `bar == 3`（无 `__syncthreads()` 泄露）；Stage 1 后现有 4DGS 变体通过编译 + `bar == 3` + 单帧数值冒烟回归；
   - `ed3dgs_dual_v8` 单分支复用 SMEM 严格 `<= 35.0 KB`（融合 `r8_b64` `<= 38.0 KB`）；`d3dgs_coloc_v8`（`4R+8D`）SMEM `<= 69.5 KB`，在 Thor 上稳驻 `3 CTA/SM`。
2. **数值正确性与防漏算门禁**：
   - 校验模式下所有输出张量运行前统一 `fill_(NaN)`，运行后严禁任何 NaN/Inf 残留；
   - E-D3DGS 与 D3DGS Colocation 变体在 `early_stop_mode ∈ {0, 1, 2, 3}` 下，Raster RGB+D 输出相对 `tensor_v7_ca` 严格 **`0.00e+00` bit-exact**；
   - E-D3DGS 输出相对 `ed3dgs_serial_prefix_fp32` 满足 `MaxAbs <= 2.5e-4, RMSE <= 3.0e-5`；
   - D3DGS 输出相对 `d3dgs_serial_mlp_fp32` 满足 `MaxAbs <= 9.0e-4, RMSE <= 1.6e-4`。
3. **调度与 CUDA Graph 门禁**：
   - 校验模式下可选 2-`int` `done_tiles` 累计处理 tile 数严格等于 `raster_tiles` 与 `deform_tiles`（正式测时传 `nullptr` 零开销）；
   - `early_stop_mode ∈ {1, 2, 3}` 在 CUDA Graph 捕获与多轮回放中无隐式 Host 同步、无尾核 barrier 死锁、无 `cta_scratch` 越界访问或捕获态重分配（含 `cudaStreamIsCapturing` 门禁与 Graph 存活期地址固定契约）、无跨核 `cudaEventRecord` 及尾核 `clock64()` / `assignments` 埋点。
4. **性能与文档沉淀门禁**：
   - 完成 E-D3DGS（`dual`）与 D3DGS（核心口径 MLP + Raster，附注 `prefix`）在 Thor 上的 `mode=0..5`、`early_stop_mode`（默认 `0` 及显式开启 `1 / 3` + `min_stop_tiles`）CUDA Graph 整段总耗时对比，以及核心代表变体的 `ncu` 拆分耗时与瓶颈归因（含 \(\alpha\)、L1/TEX%、Global/Local Sectors、Off-L2 Miss、Overlap%）；
   - 实验结果回填至 `.agents/docs/colocation-design-and-principles.md` 与 `.agents/docs/deform-models-and-optimization.md`，并新建对应 `.agents/tasks/` 任务记录跟踪执行进度（注：本 Spec 定义已确认的设计与验收门禁，不包含自动跨设备传输数据授权）。
