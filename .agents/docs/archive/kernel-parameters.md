# 内核变体与超参说明

本项目的性能可调项分为**编译期变体（`loader.py` / 预处理器宏）**和**运行期参数（`ext.forward` / `bench.py` CLI）**两层。

## 1. 编译期变体（`--variant` / `loader.py`）

`loader.py` 通过 `torch.utils.cpp_extension.load` 为每个变体生成独立的扩展模块名（`gsplat_ca_bench_<variant>`），不同变体可在同一进程中共存。基础编译选项统一为 `-O3 --use_fast_math -lineinfo --ptxas-options=-v`。

| `variant` | Raster Warps | Deform Warps (Groups) | `GSPLAT_MIXED_MIN_BLOCKS` | 附加编译宏与特点 |
| --- | --- | --- | --- | --- |
| `tensor_v7_ca`（默认） | 8 (256 threads) | 4 (1 组, 128 threads) | 4 | 标准 384 线程融合 CTA |
| `tensor_v7_ca_wide` | 8 | 4 (1 组) | 4 | 开启 `GSPLAT_MIXED_WIDE_RASTER` |
| `tensor_v7_ca_wide_r6` | 6 (192 threads) | 4 (1 组) | 4 | 缩减 Raster warp 至 6 |
| `tensor_v7_ca_wide_r4` | 4 (128 threads) | 4 (1 组) | 4 | 缩减 Raster warp 至 4 |
| `tensor_v7_ca_wide_r4_d8` | 4 | 8 (2 组, 256 threads) | 4 | 2 组 Deform warp，偏重 MLP 吞吐 |
| `tensor_v7_ca_wide_r8_d8` | 8 | 8 (2 组) | 4 | 512 线程 CTA，高并发 Raster + 双组 Deform |
| `tensor_v7_ca_wide_r8_d8_3cta` | 8 | 8 (2 组) | 3 | 放宽驻留 CTA 要求至 3，并设 `GSPLAT_MIXED_BACKBONE_UNROLL=8` |
| `tensor_v7_ca_wide_r8_d8_reuse` | 8 | 8 (2 组) | 1 | 开启 `GSPLAT_MIXED_REUSE_WEIGHTS=1` 复用权重 |
| `tensor_v7_ca_wide_r8_d8_lean` | 8 | 8 (2 组) | 1 | 同时开启 `REUSE_WEIGHTS=1` 与 `GSPLAT_MIXED_PAIRED_LEAN=1`（无 profile 的精简快速路径） |

## 2. 运行期参数（`ext.forward`）

`bindings_tensor_v7_ca.cpp` 中的函数签名为：

```python
ext.forward(
    raster,
    mlp,
    width,
    height,
    blocks=0,
    mode=2,
    profile=False,
    candidate_aware=True,
)
```

### `blocks`（CLI：`--blocks`，默认 `0`）
- 控制内核启动的物理线程块数（`gridDim.x`）。
- **`blocks == 0`**：采用 direct logical grid，自动设 `gridDim.x = raster_tiles = ceil(width / 16) * ceil(height / 16)`（`1352×1014` 对应 `85 × 64 = 5,440` 个 CTA）。
- **`blocks > 0`**：显式指定物理 CTA 数量（persistent-block 风格），超出部分由 grid-stride 循环处理。
- **约束**：`candidate_aware` 配对仅在 `gridDim.x == raster_tiles` 时生效。

### `mode`（CLI：`--mode`，取值 `0`–`5`，默认 `2`）
控制融合外壳内各子组的激活状态或切换到独立非融合 kernel，用于消融与归因：

| `mode` | 执行路径 | 行为说明 | 是否支持 `profile=True` |
| --- | --- | --- | --- |
| `0` | 融合 kernel 外壳 | 仅 Raster warp 组执行，Deform warp 组跳过 | 是 |
| `1` | 融合 kernel 外壳 | 仅 Deform warp 组执行，Raster warp 组跳过 | 是 |
| `2` | 融合 kernel 外壳 | **完整融合模式**（默认）：Raster 与 Deform warp 组同 CTA 并发 | 是 |
| `3` | 独立 kernel | 同一流上串行启动 `raster_forward` 与 `mlp_forward` | 否 |
| `4` | 独立 kernel | 仅启动独立 Raster kernel | 否 |
| `5` | 独立 kernel | 仅启动独立 MLP kernel | 否 |

### `candidate_aware`（CLI：`--candidate-aware` / `--no-candidate-aware`，默认 `True`）
控制当 Deform tile 数（`ceil(N / 16)`）多于 Raster tile 数（`raster_tiles`）时，额外 Deform tile 的分配策略：

- **触发条件**：`candidate_aware == True` 且 `gridDim.x == raster_tiles` 且 `0 < deform_tiles - raster_tiles < raster_tiles`。
  - 以 `flame_steak`（\(N = 111{,}525\)，`1352×1014`）为例：`raster_tiles = 5,440`，`deform_tiles = 6,971`，额外 `extra = 1,531` 个 Deform tile，满足触发条件。
- **`True`（默认）**：kernel 直接读取 `raster.offsets` 计算各像素 tile 的候选高斯数，将 `raster_tiles` 划为 `extra` 个区间组，把每个额外 Deform tile 优先分配给组内**候选高斯数最多（光栅化耗时最长）的 CTA**，以隐藏额外 MLP 计算延迟。
- **`False`**：退化为普通 grid-stride 分配（将额外 Deform tile 顺序分配给前 `extra` 个 CTA）。

### `profile`（布尔值，默认 `False`）
- 仅在 `mode in (0, 1, 2)` 时可设为 `True`。
- 开启后，融合 kernel 会额外填充返回值 `out[8]`（每 CTA 的 Raster/Deform `clock64()` 起止时间戳，形状 `[physical, 4]`）与 `out[9]`（配对分配与候选数诊断表，形状 `[physical, 4]`），便于分析子组重叠度与长尾分布。开启会引入额外同步与全局写回，正式测延迟时应保持 `False`。

## 3. 辅助导出接口

- `ext.raster_forward(raster, width, height)`：运行同源独立光栅化 kernel。
- `ext.mlp_forward(mlp, blocks=0)`：运行同源独立 Tensor Core MLP kernel（`blocks=0` 时 grid 为 `ceil(N / 16)`）。
- `ext.resources()`：返回融合 kernel 的 `[registers_per_thread, static_shared_bytes, dynamic_shared_bytes, block_threads, active_blocks_per_sm]`。
- `ext.standalone_resources()`：返回 `[solo_raster_resources, solo_mlp_resources]`。
