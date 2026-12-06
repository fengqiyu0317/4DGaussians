# 4DGS 融合 Kernel 中 Deform MLP 数据流优化参考（方案 3 与方案 4）

状态：设计参考（静态分析与架构方案，未经目标 GPU NCU 实测验证）。

## 1. 适用范围与基准条件

本文档面向 `4DGaussians` 仓库中的 Raster + Deform MLP 融合推理路径，涉及以下核心源码与符号：

- Deform MLP 设备实现：`4DGaussians/tacker_ext/include/deform_mlp_device.cuh`（`deform_mlp_tensor_tail_device_impl_v7`、`DeformMlpScratchV2`、`deform_backbone_reuse_weights`、`deform_head_linear_v4`、`deform_tail_tensor_matmul_v6`、`deform_tail_tensor_epilogue_v5`）
- 融合 Kernel 入口：`4DGaussians/gsplat_mixed_ext/mixed_tensor_v7_ca.cu`（`GSPLAT_CA_MIXED_KERNEL`、`gsplat_mix_render_deform_tensor_v7_ca_wide_r8_d8_lean`、`RasterScratch`）及 `4DGaussians/gsplat_mixed_ext/__init__.py`

文中的字节数与流量估算均基于以下固定工作负载与目标硬件参数，更换场景、网络结构或硬件后需重新核算：

| 维度 | 基准假设 |
| :--- | :--- |
| 场景与模型 | `flame_steak`（`iteration_14000`），高斯数 \(N = 111{,}525\)，分辨率 `1352×1014`（5,440 个 16×16 Raster tile） |
| Deform MLP 结构 | 输入 `[N, 32]` FP32（14.3 MB）；Backbone `32×128` FP32（16 KB）；5 个 Head 第一层 `[5, 128, 128]` FP16（160 KB）；5 个 Head Tail 补齐权重 `[112, 128]` FP16（28 KB）；5 个独立输出 `[N, 3/3/4/1/48]` FP32（共 26.3 MB） |
| 权重与流式基线 | 整套 MLP 权重约 204 KB；单帧不可省的流式 DRAM I/O（输入特征 + 5 个输出）约 40.6 MB |
| 参考硬件 A（端侧） | Jetson AGX Orin（`sm_87`）：16 SM，4 MB L2，单 SM 最大 164 KB SMEM（与 L1 共享 192 KB） |
| 参考硬件 B（桌面） | RTX A6000（`sm_86`）：84 SM，6 MB L2，单 SM 最大 100 KB SMEM（与 L1 共享 128 KB） |

---

## 2. 现有实现中的带宽争用根因

当前融合 kernel 采用 Activation-Stationary 路线，每个 Deform worker 每次仅处理 `kDeformRows = 16` 行，存在四个放大带宽争用的执行特征：

1. **极小行分块导致权重高频重读**：111,525 个高斯切分为 6,971 个 16-row tile，每个 tile 均从全局内存重新读取约 204 KB 权重（单帧累计约 1.4 GB 权重读请求）。单个 Head 的 `16×128×128` FP16 GEMM 权重算术强度仅 \(16\text{ FLOP/B}\)，重度受限于缓存带宽。默认 `ReuseWeights=false` 时，Backbone 权重在每个 16-row tile 内还会被重复请求 16 次。
2. **Tile 内顺序遍历 5 个 Head 破坏 L1 局部性**：每个 16-row tile 内依次扫过 `head = 0..4`（188 KB 权重），进入下一个 tile 时前序 head 的权重已被挤出 L1。
3. **SMEM 占用挤压 L1 容量**：`DeformMlpScratchV2` 单组占 14,848 B（`r8_d8` 双组占 29,696 B），叠加 `RasterScratch`（7,168 B 或 wide 版 10,240 B）后，多 CTA 驻留会压缩可用 L1 容量，迫使 Deform 权重与 Raster 的不规则 gather 访存（`means2d`、`conics`、`colors`、`opacities`、`flatten_ids`）在 L2 通道正面争抢。
4. **窄输出写回合并度低**：前 4 个 head 输出宽度仅为 3、3、4、1（每行 4–16 字节），在 `deform_tail_tensor_epilogue_v5` / `deform_tail_write_strided` 下 warp 内有效 lane 少，易产生非对齐/部分 sector 写回，放大 L2 写流量。

**为何不优先采用“全量 \(N\) 权重常驻 + 全局 Atomic 同步”**：
全量扫描 \(N = 111{,}525\) 行再切层会把 `activated`（28.55 MB）及各 head `hidden`（各 28.55 MB）写入全局内存，远超 4–6 MB L2，直接转化为 170–457 MB 的 DRAM 读写并冲刷 Raster 的 L2 热点；同时，全卡 Atomic Barrier 在 Raster tile 负载极不均衡时会引发严重的自旋等待（straggler 放大）。

---

## 3. 两方案共用的前置条件与正交辅助优化

### 3.1 Persistent Kernel 调度模型

两套方案均建立在 **Persistent Kernel** 之上：

- 启动物理常驻 CTA 总数 \(P\)（`gridDim.x = P`），满足：
  $$P \le \text{numSMs} \times \text{active\_CTAs\_per\_SM}$$
- Raster subgroup 与 Deform subgroup 各自维护独立的轻量级 `atomicAdd` 任务游标（动态工作队列），彻底解耦 Raster 重 tile 与 Deform 进度，避免一侧负载不均拖慢另一侧。
- 在当前仓库中，需确保与 CUDA Graph 重放兼容（游标清零放入 Graph 内或通过预置 reset kernel 完成）。

### 3.2 与数据流正交的低成本辅助优化（建议同步评估）

1. **Backbone 权重复用**：沿用 `deform_backbone_reuse_weights` 思路（单次加载权重服务多行 FMA），直接将 Backbone 权重读请求压低 4× 以上。
2. **窄输出打包写回**：将前 4 个窄 head（`3 + 3 + 4 + 1 = 11` float）打包写入单个连续对齐缓冲区（如步长 12 或 16 float），由后续 `finish_full_mlp_task` 消费，显著改善写合并度。
3. **硬件 L2 持久化（`cudaAccessPolicyWindow`）**：在 Ampere+（`sm_86`/`sm_87`）上将 ~204 KB MLP 权重显存标记为 `cudaAccessPropertyPersisting`，零同步点、低侵入地防止 Raster 流式 gather 将权重逐出 L2。

---

## 4. 方案 3：Persistent 大行块 Activation-Stationary（SMEM 内全层融合）

### 4.1 核心思路与执行逻辑

保持“中间激活全程留在 SMEM、零跨 CTA 同步”的优势，通过将每个 Deform worker 单次处理的行数从 `16` 扩大到 \(M \in \{32, 64\}\)，直接成倍摊薄权重读流量。

```text
// 每个常驻 CTA 的 Deform subgroup 独立执行，无全局 barrier
while (tile = atomicAdd(&deform_cursor, 1) < ceil(N / M)):
    row_begin = tile * M
    // 1. 分 16-row micro-tile 读入 features 并算完 M 行的 Backbone + ReLU
    //    将全部 M 行的 FP16 activated 留在 SMEM（M=32 占 8 KB，M=64 占 16 KB）
    for micro in 0..(M/16 - 1):
        load features[16, 32] -> Backbone(ReuseWeights) + ReLU -> s.activated[micro]
    CTA 内 bar.sync()

    // 2. 外层遍历 head，内层连续扫完 M/16 个 micro-tile
    //    同一 head 的权重连续服务 M 行，hidden 仍在 16-row SMEM 中复用（零落盘）
    for head in 0..4:
        for micro in 0..(M/16 - 1):
            Head1 Linear (读 s.activated[micro]) -> SMEM 内 ReLU -> Tail Linear -> 写最终 delta
        CTA 内 bar.sync()
```

关键点在于：**`s.activated` 扩大到 \(M\) 行，而 `s.hidden` 仍保持 16 行 micro-tile 复用**，从而在不按比例撑爆 `hidden` 缓冲的前提下，将单个 head 的权重复用率提升 2×–4×。

### 4.2 收益分析（静态估算）

- **权重读流量**：相比 `M=16`，`first_weights` 与 `packed_tail_weights` 的读请求直接下降 **2×（\(M=32\)）到 4×（\(M=64\)）**；配合 `ReuseWeights`，Backbone 权重读请求下降 **8×–16×**。
- **中间激活流量**：**0 额外 L2 流量、0 额外 DRAM 流量**。
- **同步与尾延迟**：**0 全局 barrier**，仅极轻量的 tile 领取 `atomicAdd`，不受重 Raster SM 拖累。
- **实现风险低**：不改变现有“单 CTA 独立完结一行输出”的语义，易于与现有 `deform_mlp_device.cuh` 及数值回归测试对接。

### 4.3 资源约束（SMEM / 寄存器 / Occupancy）

以单组 Deform + `RasterScratch`（wide 版 10,240 B / 非 wide 版 7,168 B）估算单 CTA SMEM：

| 缓冲项 | 现行 `M=16` | 方案 3（`M=32`） | 方案 3（`M=64`） | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| `s.features`（16 行复用） | 2,048 B | 2,048 B | 2,048 B | 仅 Backbone 阶段使用，可与 `s.hidden` union 复用 |
| `s.activated`（`M × 136` FP16） | 4,352 B | 8,704 B | 17,408 B | 保留 8-half padding 避免 WMMA bank conflict |
| `s.hidden`（16 行复用） | 8,448 B | 8,448 B | 8,448 B | 仅存当前 16-row micro-tile 的 Head1/Tail 中间结果 |
| Deform SMEM 小计（无 union） | 14,848 B | 19,200 B | 27,904 B | 若 `features` 与 `hidden` union，可再省 2,048 B |
| + `RasterScratch`（7.2 / 10.2 KB） | 22.0 / 25.1 KB | 26.4 / 29.4 KB | 35.1 / 38.1 KB | 单组 Deform 场景 |

Occupancy 影响（静态上限估算，未计寄存器限制）：
- **\(M = 32\)**：单 CTA 约 26–29 KB（union 后 24–27 KB），在 A6000（100 KB SMEM）上仍可保住 **3–4 CTA/SM**，在 Orin（164 KB SMEM）上轻松保住 **4 CTA/SM**，对 Raster 几乎无伤。
- **\(M = 64\)**：单 CTA 约 35–38 KB，在 A6000 上会压低到 **2 CTA/SM**，可能伤及 Raster 隐藏延迟能力；在 Orin 上仍可容纳 **3–4 CTA/SM**，但会进一步压缩 L1 缓存容量。
- **双 Deform 组（`r8_d8`）**：每 CTA 需 2 份 Deform SMEM，\(M=32\) 时单 CTA 已接近 45–48 KB，通常**不建议与 `r8_d8` 同时开启**（单组 `M=32/64` 往往已能覆盖 Deform 吞吐且更省 SMEM）。

### 4.4 风险与边界

- **Occupancy 拐点风险**：若 \(M=64\) 或寄存器数上升导致驻留 CTA 数从 4 跌到 2，Raster 耗时回退可能抵消 Deform 带宽收益。
- **MLP 加深扩展性有限**：若未来每个 head 增加多层 `128×128` 权重，方案 3 虽然 SMEM 占用仍为 \(O(1)\)（通过 `s.hidden` Ping-Pong），但单次 \(M\) 行循环内扫过的权重总量随层数 \(L\) 线性增长，权重复用率被 SMEM 锁死在 32–64 行，L1 驱逐会重新抬头。

---

## 5. 方案 4：单 CTA 局部 Chunk（Per-CTA 私有 L2 缓冲，无全局同步）

### 5.1 核心思路与 \(P\) 的作用

为了突破 SMEM 对行块大小 \(M\) 的硬限制，同时避免全卡同步的死锁与自旋风险，方案 4 利用 Persistent Kernel 固定只有 \(P\) 个常驻 CTA 的特性，为每个常驻 CTA 预分配一块极小的**全局内存私有暂存槽** `workspace[P][M_local][128]`（FP16）。

只要所有 \(P\) 个 CTA 的私有槽总大小明显小于 L2 容量，且每个 CTA 反复原地覆写自己的 `workspace[blockIdx.x]`，这块暂存区就会在整帧内自然留在 **L2 热区**，不落 DRAM。

### 5.2 执行逻辑与权重放置策略

取局部行块 \(M_{\text{local}} \in \{64, 128\}\)（对应 4 或 8 个 16-row micro-tile），将 \(N\) 个高斯切成 \(\lceil N / M_{\text{local}} \rceil\) 个 Local Chunk（\(M_{\text{local}}=128\) 时为 872 块）：

```text
// 预分配全局私有工作区：workspace[P][M_local][128] (FP16)
// 每个常驻 CTA (b = blockIdx.x) 独立循环，完全不需要跨 CTA 的全局 barrier
while (chunk = atomicAdd(&deform_cursor, 1) < ceil(N / M_local)):
    chunk_begin = chunk * M_local

    // 阶段 A：连续算完 M_local 行的 Backbone + ReLU
    // 可选将 16 KB backbone_weight 载入 SMEM（与阶段 B 复用的 union 空间）
    for micro in 0..(M_local/16 - 1):
        load features[16, 32] -> Backbone + ReLU -> 写入 workspace[b][micro*16 : +16, 128]
    CTA 内 bar.sync()

    // 阶段 B：外层按 head 循环，内层连续扫完 M_local 行（复用同一 head 权重 M_local/16 次）
    for head in 0..4:
        // 可选将当前 head 的 packed_tail_weights（仅 4~12 KB）载入 SMEM 常驻
        for micro in 0..(M_local/16 - 1):
            从 workspace[b]（L2 热命中）读 16 行 activated (4 KB) 到 SMEM
            -> Head1 Linear（first_weights[head] 32 KB 靠 L1/L2 高命中复用）
            -> SMEM 内 ReLU（hidden 不写回 L2/DRAM）
            -> Tail Linear（复用 SMEM 中的 tail 权重）
            -> 写出最终 delta 输出
        CTA 内 bar.sync()
```

**关于权重是否全部放入 SMEM 的明确结论**：**不会，也放不下。**
- 整套权重 204 KB 超过单 SM 物理 SMEM 上限。
- 方案 4 采用**分阶段选择性驻留**：
  - **小权重分时进 SMEM（union 复用）**：阶段 A 放 `backbone_weight`（16 KB，若转 FP16 仅 8 KB），阶段 B 放当前 head 的 `packed_tail_weights`（head 0–3 仅 4 KB，head 4 仅 12 KB），总 SMEM 基本不涨。
  - **大权重（`first_weights[head]`，32 KB/head）不整块进 SMEM**：避免把单 CTA SMEM 推到 50+ KB 拖垮 occupancy；改由“固定单 head 连续扫 `M_local/16` 个 micro-tile”的循环序将当前活跃权重工作集从 188 KB 压到 **32 KB**，靠 L1/L2 高命中复用。

### 5.3 收益分析（静态估算）

- **权重读流量**：以 \(M_{\text{local}} = 128\) 计，权重读请求相比原版 `M=16` 下降 **8×**（若 \(M_{\text{local}} = 256\) 可降 16×）。
- **DRAM 流量**：只要满足 L2 容量预算，私有 `workspace` 反复覆写留在 L2，**不新增 DRAM 流量**。
- **同步开销**：**0 全局 barrier**，完全无跨 SM 自旋等待。
- **SMEM / Occupancy 友好**：单 CTA SMEM 维持在接近现行 `M=16` 的水平（约 15 KB Deform + RasterScratch），比方案 3 的 `M=64` 更容易保住高 occupancy。
- **对深层 MLP 的扩展性更强**：若未来单个 head 或 backbone 增加到 \(L\) 层 `128×128`，可将 `workspace[b]` 扩展为 L2 内的双缓冲 Ping-Pong（`ws_A[b]` / `ws_B[b]`），外层按层 `l = 1..L` 推进、内层连续扫完 `M_local` 行，使每一层执行时的活跃权重工作集始终锁定在 32 KB。

### 5.4 资源约束与硬件适配边界（核心公式）

方案 4 的硬约束在 **L2 容量** 而非 SMEM：

$$P \times B \times (M_{\text{local}} \times 128 \times 2\text{ B}) + W_{\text{active}} + R_{\text{L2}} < \text{L2 容量}$$

其中 \(B = 1\)（当前浅层单缓冲，仅存 Backbone 输出）或 \(B = 2\)（深层 MLP 的 L2 Ping-Pong 双缓冲），\(R_{\text{L2}}\) 为留给并发 Raster 的 L2 空间（建议至少预留 L2 的 40%–50%）。

按两类目标硬件核算安全参数区（\(B=1\) 浅层场景）：

| 目标硬件 | L2 总容量 | 典型常驻 \(P\) | \(M_{\text{local}}=64\)（16 KB/CTA） | \(M_{\text{local}}=128\)（32 KB/CTA） | 参数建议 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Jetson AGX Orin**（16 SM） | 4 MB | 64（4 CTA/SM） | 1.0 MB（占 L2 25%） | 2.0 MB（占 L2 50%） | 优先试 `64` 或 `128`；若 Raster 敏感则选 `64` |
| **RTX A6000**（84 SM） | 6 MB | 252（3 CTA/SM） | 4.0 MB（占 L2 67%） | **8.0 MB（溢出 L2！）** | **禁止直接用 `P=252, M=128`**；需降为 `M_local=64` 或限制 Deform 活跃 \(P\) |

### 5.5 风险与边界

1. **L2 溢出反噬风险**：在 SM 数多的 GPU（如 A6000）上，若 \(P \times M_{\text{local}}\) 配置过大，私有缓冲总和超过 L2 会退化为真实 DRAM 读写，反而加剧带宽争用。
2. **与 Raster 争抢 L2 容量**：即便总私有缓冲未超过 L2（如占到 50%），也会压缩 Raster 的可用 L2 空间，需通过实测确认 Raster 耗时未发生明显回退。
3. **新增 L2 内部读写流量**：相比方案 3 的“零 L2 激活读写”，方案 4 每个 chunk 需写 1 遍 `workspace`（全帧 28.55 MB L2 写）+ 5 个 head 各读 1 遍（全帧 142.8 MB L2 读）。这笔开销只有在“省下的权重重读流量 + 改善的 L1 命中”明显大于 L2 激活读写时才净赚。
4. **极深 MLP 边界**：若未来 MLP 总权重本身超过 L2 容量（数 MB 级），由于方案 4 各 CTA 异步跑在不同层，全卡活跃权重总和仍可能击穿 L2；到该规模应优先评估拆分独立 GEMM kernel，而非在融合 kernel 内强加多轮全局同步。

---

## 6. 两方案横向对比与推荐验证路径

### 6.1 方案 3 vs 方案 4 对比

| 对比维度 | 方案 3（大行块 Activation-Stationary） | 方案 4（单 CTA 局部 Chunk + 私有 L2 缓冲） |
| :--- | :--- | :--- |
| 行分块粒度 | \(M = 32\)（推荐）或 \(64\) | \(M_{\text{local}} = 64\)（A6000）或 \(128\)（Orin） |
| `activated` 存放位置 | SMEM | 全局内存私有槽（L2 常驻） |
| 权重读流量降幅（vs `M=16`） | 2×–4× | 4×–8×（`M_local=64/128`） |
| 额外 L2 激活读写 | **0** | 写 1 遍 + 读 5 遍（L2 内，不落 DRAM） |
| 跨 CTA 同步 | **0 全局 barrier** | **0 全局 barrier** |
| 主要资源瓶颈 | **SMEM 容量 / Occupancy** | **L2 容量（受 \(P\) 制约）** |
| 跨设备可移植性 | 高（仅依赖单 SM 资源） | 中（\(M_{\text{local}}\) 需按设备 SM 数与 L2 调参） |
| 加深 MLP 扩展性 | 弱（权重复用锁死在 32–64 行） | 较强（可升级 L2 Ping-Pong，单层锁定 32 KB） |

### 6.2 推荐实验与验证顺序

在修改内核前，建议先按以下顺序建立归因基线并小步验证（每次只变一个变量，避免混淆归因）：

1. **基线归因采集**：利用 `mixed_tensor_v7_ca.cu` 现有的 `mode=0`（仅 Raster）、`mode=1`（仅 Deform）、`mode=2`（融合），在目标 GPU 上用 NCU 采集：
   - L1/TEX 吞吐与命中率、L2 读/写 sector 数与命中率、DRAM 读/写吞吐；
   - Active Warps / Achieved Occupancy、SMEM bank conflict 与 LSU stall 占比。
2. **第一阶段（低风险、高确定性）**：落地 **Persistent 动态队列 + 方案 3（\(M=32\)，`features`/`hidden` union 控 SMEM）+ `ReuseWeights` + 窄输出打包**，并单独做一组 `cudaAccessPolicyWindow`（L2 Persisting 204 KB 权重）对照实验。
3. **第二阶段（更高权重降幅）**：若第一阶段后 NCU 仍显示权重 L2 读流量占主导且 Raster L2 命中率有余量，再实现 **方案 4**（Orin 测 \(M_{\text{local}} = 64, 128\)；A6000 测 \(M_{\text{local}} = 64\) 或控 \(P\)），重点对比：
   - 端到端融合 kernel 耗时 vs `mode=0 + mode=1` 串行耗时；
   - Raster subgroup 单独耗时是否因 L2 占用而回退；
   - 数值精度（与既有 `device_v7` 参考实现的误差保持在现有 qualification 门限内）。
