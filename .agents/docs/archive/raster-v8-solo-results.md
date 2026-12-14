# Phase 2：Raster Solo（v8 小 Batch + 保守椭圆裁剪）实验结果与 NCU 剖析报告

- **关联 Spec**：[独立算子优化与重新融合实施方案 Spec](../specs/solo-optimize-and-refuse.md)
- **设计参考**：[Raster 小 Batch 与 Warp 级裁剪优化设计参考](raster-small-batch-warp-culling-design.md)
- **任务记录**：[Phase 2：Raster Solo 模板化小 Batch + 保守椭圆裁剪实现与评测](../tasks/raster-solo-phase2.md)
- **测试条件**：NVIDIA Thor（`sm_110`，20 SMs，CUDA `13.0`，PyTorch `2.12.0+cu130`，未锁频，运行前 `nvidia-smi` 确认 GPU 利用率 `0%`）；输入快照 `inputs/flame_steak_cam00_5f.pt`（5 帧，分辨率 `1352×1014`，`5,440` 个 `16×16` tiles，`N = 111,525`）；`bench.py --solo-raster-only --ref-variant tensor_v7_ca --warmup 10 --iters 50`；`ncu` 采集 frame 0 第 2 次 kernel launch（`--launch-skip 1 --launch-count 1`）。
- **适用范围**：本报告量化结论仅适用于上述 Thor `sm_110` 硬件与 `flame_steak_cam00_5f.pt` 单相机稠密 RGB+D 场景；跨场景裁剪率随高斯尺寸分布变化。

---

## 1. 核心实现摘要

新增 Fusion-Ready 单 tile 设备函数 `gsplat_v8::raster_tile_device<RasterWarps, BatchSize>`（`csrc/include/raster_b32_device.cuh`），挂载至 `csrc/fused_v8_kernels.cu`（`gsplat_v8_raster_standalone_kernel`）与 `loader.py`（`RASTER_V8_VARIANTS`）：

1. **命名 Barrier 隔离与单缓冲保护**：固定使用 `kRasterBarId = 1`（`bar.sync 1` 与 `bar.red.popc.u32 ..., 1`），严禁 `__syncthreads()`；批首 `subgroup_popc` 同步同时承担上一批 SMEM 覆写保护，每批仅 2 次 subgroup 同步，全核硬件 barrier 为 `2`（满足 `<= 2` 门禁）。
2. **紧凑 `RasterScratchB32<BatchSize>` 与属性拆分协同加载**：`batch=32` 仅占 `1,280 B`（较 `solo_r_wide` 的 `10,240 B` 降低 **`-87.5%`**），`batch=64` 占 `2,560 B`（`-75.0%`）；由 `warp 0/1/2`（`r8+b64` 下扩展为 6 warps）分别并行加载 `xy`、`conic_opacity`、`rgbd`。
3. **单拍 `__ballot_sync` 保守椭圆裁剪**：利用正定二次型在矩形域的凸性定理，沿近侧两条边求解析最小值 \(\sigma_{\min}\)，叠加相对与绝对安全裕度后与 \(\tau = \ln(255 \cdot \text{opacity})\) 比较（对非正定/退化 conic 或 `NaN` 强制不裁剪），再按 `__ffs(mask) - 1` 严格前到后混合。
4. **双形态模板化**：
   - **形态 1（`r8`, `8×4`, \(P=1\)）**：`2×4` 紧凑 `8×4` warp 块，写回时重算坐标，配合 `min_blocks=6` 匹配融合态 `384 × 4 = 1,536 threads/SM` 寄存器红线；
   - **形态 2A（`r4`, `8×8`, \(P=2\)）**：`2×2` 紧凑 `8×8` warp 块，每线程负责竖向 `1×2` 两像素，单次 SMEM 加载供双像素复用，保留与基线完全一致的二次型 FMA 表达式以确保严格 bit-exact。

---

## 2. 4 变体性能、资源与数值门禁矩阵（5 帧汇总）

| 变体名 | Warp / 像素形态 | `BatchSize` | 5 帧中位数耗时 | 相对 `solo_r_wide` 加速 | Regs / Thread | Static SMEM | Local Spill (St/Ld) | Hardware Barriers | Active CTAs/SM (Solo) | `ref_rgb_max_abs_diff`（全 5 帧） |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `tensor_v7_ca_wide`（基线 `solo_r_wide`） | `8R` (`16×2`, P=1) | 256 | 3.080 ms | 1.00× | 40 | 10,240 B | 0 / 0 B | 2 | 6 | `0.00e+00` |
| `raster_v8_r8_b32` | `8R` (`8×4`, P=1) | 32 | **2.269 ms** | **1.36×** | **37** (`<=40`) | **1,280 B** (`<=2 KB`) | **0 / 0 B** | **2** | 6 | **`0.00e+00`** |
| `raster_v8_r8_b64` | `8R` (`8×4`, P=1) | 64 | **2.226 ms** | **1.38×** | **38** (`<=40`) | 2,560 B | **0 / 0 B** | **2** | 6 | **`0.00e+00`** |
| `raster_v8_r4_b32` | `4R` (`8×8`, P=2) | 32 | **2.570 ms** | **1.20×** | **52** (`<=64`) | **1,280 B** (`<=2 KB`) | **0 / 0 B** | **2** | 9 | **`0.00e+00`** |
| `raster_v8_r4_b64` | `4R` (`8×8`, P=2) | 64 | 2.645 ms | 1.16× | **56** (`<=64`) | 2,560 B | **0 / 0 B** | **2** | 9 | **`0.00e+00`** |

- **数值门禁**：全部 4 变体在 5 帧上均达成严格 bit-exact（`ref_rgb_max_abs_diff == 0.00e+00`）。
  - 实测踩坑记录：在 `r4` 形态初版中，提前提取 `a_dx2 = conic.x * dx * dx` 与 `b_dx = conic.y * dx` 会改变 `--use_fast_math` 下的 FMA 结合顺序，引起约 1 ULP 差异并在 `alpha == 1/255` / `next_T == 1e-4` 阈值处产生最大 `5.95e-02` 跳变；恢复与基线同构的二次型表达式后（仍保留 `dx` 与 SMEM 三属性单次加载复用），全 5 帧立即归零为 `0.00e+00`。
- **资源门禁**：`r8_b32`（`37 regs`）与 `r8_b64`（`38 regs`）均严守 `<= 40 regs`；`r4_b32`（`52 regs`）与 `r4_b64`（`56 regs`）均远低于 `<= 64 regs`；全部变体 `0 B` spill、`2 barriers`；`batch=32` SMEM 为 `1,280 B <= 2 KB`。

---

## 3. 里程碑 `ncu` 硬件计数器对比（vs `solo_r_wide` 基线）

| 硬件指标 | 基线 `solo_r_wide` (`v7, b256`) | `raster_v8_r8_b32` | `raster_v8_r8_b64` | `raster_v8_r4_b32` |
| --- | ---: | ---: | ---: | ---: |
| **Duration (`ncu` frame 0)** | ~3.08 ms | 2.273 ms | **2.226 ms** | 2.572 ms |
| **SMEM Load Wavefronts** | `34.80 M` | `20.11 M` (`-42.2%`) | `20.16 M` (`-42.1%`) | **`11.20 M` (`-67.8%`)** |
| **SMEM Store Wavefronts** | — | `416.1 K` | `438.8 K` | `415.6 K` |
| **SMEM Load / Store Bank Conflicts** | — | `86.7 K` / `21.9 K` | `58.8 K` / `29.8 K` | `39.2 K` / `21.3 K` |
| **Global Load Sectors** | `8.61 M` | `8.35 M` (`-3.1%`) | `8.63 M` (`+0.2%`) | `8.30 M` (`-3.6%`) |
| **Local Load / Store Sectors** | — | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** |
| **L1/TEX Throughput** | `48.50%` | `40.81%` | `42.08%` | **`23.56%`** |
| **L1/TEX 等效预算 (\(T \times \text{L1\%}\))** | **`1.49 ms-eq`** | **`0.926 ms-eq` (`-37.9%`)** | **`0.937 ms-eq` (`-37.1%`)** | **`0.605 ms-eq` (`-59.4%`)** |
| **L1 Sector Hit Rate** | — | `52.65%` | `52.06%` | `52.10%` |
| **L2 Total Bytes (`lts__t_bytes`)** | — | `233.3 MB` | `241.2 MB` | `232.8 MB` |
| **Active Warps %** | — | `98.39%` | `97.72%` | `73.52%` |
| **Stall: `barrier`** | — | `4.66` | **`3.40` (`-27.0%`)** | **`2.87`** |
| **Stall: `short_scoreboard`** | — | `2.26` | `2.21` | **`0.96`** |
| **Stall: `wait`** | — | `2.61` | `2.59` | `2.11` |
| **Stall: `long_scoreboard`** | — | `0.77` | `0.80` | `0.64` |

---

## 4. 关键发现与对 Phase 3（Re-Fused）的启示

1. **SMEM 读流量与 L1/TEX 预算大幅压缩**：
   - `r8`（`8×4` 保守椭圆裁剪）将 SMEM Load Wavefronts 从 `34.80M` 砍至 **`20.11M`（`-42.2%`）**，L1/TEX 等效预算从 `1.49 ms-eq` 压至 **`0.926 ms-eq`（`-37.9%`）**；
   - `r4`（`8×8` 裁剪 + 竖向 `1×2` 双像素共享单次 SMEM 读）将 SMEM Load Wavefronts 进一步砍至 **`11.20M`（`-67.8%`）**，L1/TEX 吞吐骤降至 **`23.56%`**，L1/TEX 等效预算仅 **`0.605 ms-eq`（`-59.4%`）**，`short_scoreboard` stall 低至 `0.96`。
2. **`batch=32` vs `batch=64` 的 `barrier` stall 权衡已量化**：
   - 在 `r8` 下，`batch=32` 的 `barrier` stall 升至 `4.66`（8 warps 高频同步）；切至 `batch=64` 后 `barrier` stall 降至 `3.40`（`-27.0%`），solo 延迟反而更优（`2.226 ms` vs `2.269 ms`），仅多占 `1,280 B` SMEM。
   - 在 `r4` 下，因仅 4 warps 参与同步，`batch=32` 的 `barrier` stall 仅为 `2.87`，且 `batch=32`（`2.570 ms`）快于 `batch=64`（`2.645 ms`，后者受 3 warps 两轮串行加载开销影响）。
3. **Phase 3 融合组合强推荐**：
   - **`4R + 4D`（`raster_v8_r4_b32` + `deform_v8_m32_fp16`）**：总线程 `256`，单 CTA 静态 SMEM 仅 `18.8 KB`（`4 CTAs/SM` 合计 `75.2 KB`，较 `tensor_v7_ca_wide` 每 SM 释放 `~25.6 KB` L1），寄存器 `52 / 48 <= 64` 零 spill，且两算子 solo 耗时高度均衡（`2.57 ms` vs `2.61 ms`），叠加 L1/TEX 预算仅 `0.61 + 2.33 = 2.94 ms-eq`（原基线 `6.31 ms-eq`，下降 **`-53.4%`**）；
   - **`8R + 4D`（`raster_v8_r8_b32/b64` + `deform_v8_m32_fp16` / `m64_fp16`）**：作为头对头对照，评估 `r8` 更低 solo 延迟（`2.23–2.27 ms`）与 `r4` 更低 L1/TEX 占用及更宽松 `64 regs` 包络在融合态下的最终胜负。
