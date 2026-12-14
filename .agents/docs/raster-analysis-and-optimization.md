# Rasterization 基线、瓶颈分析、优化方案与实测结果

> 本文档汇总三模型共享的 3DGS 前向光栅化（RGB+D `16×16` tile 混合）基线画像、硬件瓶颈、v8 优化设计与分设备实测结果。详细设计草案与历史单帧原始数据见 [archive/raster-small-batch-warp-culling-design.md](archive/raster-small-batch-warp-culling-design.md) 与 [archive/raster-v8-solo-results.md](archive/raster-v8-solo-results.md)。

---

## 1. 基准负载画像

当前统一基准快照为 `inputs/flame_steak_cam00_5f.pt`（`cam00` 5 帧，索引 `0, 12, 24, 36, 48`）：
- **高斯规模与分辨率**：\(N = 111{,}525\)，分辨率 `1352×1014`，对应 `85 × 64 = 5,440` 个 `16×16` Raster tiles；
- **交集规模与长尾分布**：单帧总交集数约 `1.383M`（`raster.ids` 约 `5.28 MiB`），存在显著 tile 负载长尾（`P99 / P50 = 2.19×`）；
- **输出语义**：前到后 alpha blending 输出 RGB+Depth，数值门禁要求相对原 `tensor_v7_ca` 基线严格 **`0.00e+00` bit-exact**。

---

## 2. 瓶颈归因（基于原 `v7` 基线）

对原 `tensor_v7_ca` 与 `tensor_v7_ca_wide` 的独立 Raster 内核做 `ncu` 归因，确认三大瓶颈：

1. **大 Batch（`256`）造成高 SMEM 占用与高 `L1/TEX` 压力**：
   - 原 `solo_r`（`tensor_v7_ca`）单 CTA 占 `7,168 B` SMEM，实测消耗 `73.97%` L1/TEX 吞吐与 `70.68%` LSU 管线（`23.5M` Global Load Sectors、`58.75M` SMEM Load Wavefronts）；
   - 开启宽加载的 `solo_r_wide`（`tensor_v7_ca_wide`）虽将 Global Load Sectors 压降 `-63.4%` 至 `8.61M`、SMEM Load Wavefronts 降至 `34.80M`（`L1/TEX = 48.50%`, `1.49 ms-eq`），但仍占 **`10,240 B`** SMEM 且每个高斯仍广播给全部 256 像素评估。
2. **Warp 内无效高斯计算与 SMEM 读冗余**：
   - `16×16` tile 内的大量小高斯仅覆盖局部几个像素，原实现按 `16×2` 细长条切分 warp，导致一个 warp 覆盖跨度大、难以做紧凑空间包围盒剔除，大量线程对明显落在椭圆之外的高斯做无效 SMEM 读取与二次型计算。
3. **融合态同步与资源耦合约束**：
   - 原实现依赖 CTA 级 `__syncthreads()`，在异构 Colocation 中会与同 CTA 的 Deform warp 相互阻塞；同时 `10.2 KB` Raster SMEM 会挤压同 SM 融合时的 L1 缓存与驻留 CTA 数。

---

## 3. v8 优化方案（设备无关核心设计）

实现位于 `csrc/include/raster_b32_device.cuh`（单 tile 入口 `gsplat_v8::raster_tile_device<RasterWarps, BatchSize>`），核心包含四项重构：

1. **Fusion-Ready 静态命名 Barrier 契约**：
   - 严格使用 `csrc/include/fusion_contract.cuh` 中的 `kRasterBarId = 1`（`bar.sync 1` 与 `bar.red.popc.u32 ..., 1`），禁用 `__syncthreads()`；
   - 批首 `subgroup_popc` 同步同时承担上一批 SMEM 覆写保护（单缓冲），每批仅 2 次 subgroup 同步，独立核全核硬件 barrier 严格 **`<= 2`**（融合态全核 `bar = 3`）。
2. **紧凑 `RasterScratchB32<BatchSize>` 与属性拆分协同加载**：
   - 将批大小从 `256` 压缩至 `32` / `64`：`batch=32` 仅占 **`1,280 B`**（较 `solo_r_wide` 降低 **`-87.5%`**），`batch=64` 占 **`2,560 B`**（`-75.0%`）；
   - 由 `warp 0/1/2`（`r8+b64` 下扩展为 6 warps）分别并行协同加载 `xy`、`conic_opacity`、`rgbd` 三组属性，减少分歧与等待。
3. **单拍 `__ballot_sync` 保守椭圆裁剪**：
   - 将 warp 像素块重排为紧凑矩形（`8×4` 或 `8×8`），利用正定二次型在矩形域的凸性定理，沿近侧两条边解析求最小马氏距离 \(\sigma_{\min}\)，叠加相对/绝对安全裕度后与 \(\tau = \ln(255 \cdot \text{opacity})\) 比较（对退化/非正定 conic 或 `NaN` 强制不裁剪），再以 `__ballot_sync` 聚合掩码并按 `__ffs(mask) - 1` 严格前到后混合。
4. **双形态模板化（适配不同 Colocation 配比）**：
   - **形态 1（`r8`, `8×4`, \(P=1\) 像素/线程）**：`2×4` 个 `8×4` warp 块，写回时重算坐标控寄存器 `<= 40 regs`，面向 `8R+4D` / `8R+8D` 融合；
   - **形态 2A（`r4`, `8×8`, \(P=2\) 像素/线程）**：`2×2` 个 `8×8` warp 块，每线程负责竖向 `1×2` 两像素，**单次 SMEM 加载供双像素复用**，寄存器 `<= 64 regs`，面向 `4R+4D` / `4R+8D` 融合。
   - **Bit-exact 工程约束**：在 `--use_fast_math` 下必须保持与基线同构的二次型 FMA 计算顺序（不可提前提取 `a*dx*dx` 与 `b*dx` 改写结合律，否则会在 `alpha = 1/255` / `next_T = 1e-4` 阈值处引入最大 `5.95e-02` 跳变）。

**已暂缓/后续演进方向**：
- **升级至 `32×16` / `32×32` 更大 Tile Group**：可进一步削减跨 tile 重复加载与 `barrier` 频率，但需改造预处理 `flatten_ids` 交集归并；仅当融合态 `barrier` 与 Raster SMEM 读成为首要剩余瓶颈（如 Thor 4DGS 达 `3.448 ms` 之后）时才具备高 ROI。

---

## 4. 分设备实测结果与硬件画像

### 4.1 NVIDIA Thor（`sm_110`）实测

- **测试条件**：NVIDIA Thor（`sm_110`, 20 SMs, CUDA `13.0`, PyTorch `2.12.0+cu130`, 未锁频，运行前 `nvidia-smi` 确认空闲）；`inputs/flame_steak_cam00_5f.pt`（5 帧，\(N = 111{,}525\)，`1352×1014`）；`bench.py --solo-raster-only --ref-variant tensor_v7_ca --warmup 10 --iters 50`；`ncu --clock-control none` 采集 frame `000`。
- **适用范围**：上述单视角稠密 RGB+D 场景；跨场景椭圆裁剪率随高斯屏幕投影尺寸分布变化。

**性能、静态资源与数值门禁（5 帧中位数）**：

| 变体 | Warp / 像素形态 | `BatchSize` | 5 帧中位数 | vs `solo_r_wide` | Regs/Thr | Static SMEM | Spill | Bar | CTAs/SM (Solo) | `ref_rgb_max` |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `tensor_v7_ca` (`solo_r`) | `8R` (`16×2`, P=1) | 256 | 3.909 ms | 0.79× | 37 | 7,168 B | 0 / 0 | 2 | 6 | `0.00e+00` |
| `tensor_v7_ca_wide` (`solo_r_wide`) | `8R` (`16×2`, P=1) | 256 | 3.080 ms | 1.00× | 40 | 10,240 B | 0 / 0 | 2 | 6 | `0.00e+00` |
| `raster_v8_r8_b32` | `8R` (`8×4`, P=1) | 32 | **2.269 ms** | **1.36×** | **37** | **1,280 B** | 0 / 0 | 2 | 6 | **`0.00e+00`** |
| `raster_v8_r8_b64` | `8R` (`8×4`, P=1) | 64 | **2.226 ms** | **1.38×** | **38** | 2,560 B | 0 / 0 | 2 | 6 | **`0.00e+00`** |
| `raster_v8_r4_b32` | `4R` (`8×8`, P=2) | 32 | **2.570 ms** | **1.20×** | **52** | **1,280 B** | 0 / 0 | 2 | 9 | **`0.00e+00`** |
| `raster_v8_r4_b64` | `4R` (`8×8`, P=2) | 64 | 2.645 ms | 1.16× | 56 | 2,560 B | 0 / 0 | 2 | 9 | **`0.00e+00`** |

**关键 `ncu` 硬件计数器对比（frame `000`）**：

| 指标 | 基线 `solo_r_wide` | `raster_v8_r8_b32` | `raster_v8_r8_b64` | `raster_v8_r4_b32` |
| --- | ---: | ---: | ---: | ---: |
| Duration (`ncu`) | ~3.08 ms | 2.273 ms | **2.226 ms** | 2.572 ms |
| SMEM Load Wavefronts | `34.80 M` | `20.11 M` (`-42.2%`) | `20.16 M` (`-42.1%`) | **`11.20 M` (`-67.8%`)** |
| Global Load Sectors | `8.61 M` | `8.35 M` | `8.63 M` | `8.30 M` |
| L1/TEX Throughput | `48.50%` | `40.81%` | `42.08%` | **`23.56%`** |
| **L1/TEX 等效预算 (\(T \times \text{L1\%}\))** | **`1.49 ms-eq`** | **`0.926 ms-eq` (`-37.9%`)** | **`0.937 ms-eq` (`-37.1%`)** | **`0.605 ms-eq` (`-59.4%`)** |
| L2 Total Bytes (`lts__t_bytes`) | — | `233.3 MB` | `241.2 MB` | `232.8 MB` |
| Active Warps % | — | `98.39%` | `97.72%` | `73.52%` |
| Stall: `barrier` / `short_scoreboard` | — | `4.66` / `2.26` | **`3.40`** / `2.21` | **`2.87`** / **`0.96`** |

**关键结论（Thor）**：
- `r8_b64` 取得最优 Solo 延迟（`2.226 ms`, `1.38×`），通过把 `batch` 从 32 升到 64 将 8-warp `barrier` stall 压降 `-27.0%`（`4.66 → 3.40`），仅增加 `1,280 B` SMEM；
- `r4_b32` 借助双像素 SMEM 复用将 L1/TEX 等效预算压缩至极低的 **`0.605 ms-eq`**（`-59.4%`），且 4-warp 同步天然无高 `barrier` 压力（`2.87`），是 `4R+4D` 或高 L1 压力融合场景的理想底座；
- 这两组画像（`r8_b64`: `2.226 ms, L1_eq ≈ 0.94 ms-eq`；`r4_b32`: `2.570 ms, L1_eq ≈ 0.61 ms-eq`）同时作为后续 `E-D3DGS` 与 `Deformable-3D-Gaussians` Colocation 守恒律推演的统一 Raster 基准。

### 4.2 NVIDIA Jetson AGX Orin（`sm_87`）适配要点（待实测）

- **[直接沿用]**：`raster_b32_device.cuh` 与 `bar.red.popc` 完全兼容 `sm_87`；`1,280–2,560 B` 紧凑 SMEM 在 Orin `192 KB` 统一 L1+SMEM 下比原 `10.2 KB` 更具价值。
- **[需重点关注]**：Orin 仅 **`4 MB` L2**（Thor 的 `1/8`），无法整帧驻留 `111k` 场景的全部 Raster 高斯属性（`~10+ MB`）；后续迁移 Orin 时，在 Persistent 调度下应优先验证 **2D Morton / Z-order 游标** 或 **`2×2` 超 tile 批量领取** 以压缩多 SM 并发工作集，并对只读高斯属性强化 `__ldg` 访存局部性。
