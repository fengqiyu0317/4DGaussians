# 跨设备环境、硬件规格与资源映射

> 本文档登记 `gsplat-ca-bench` 涉及的所有目标设备、精确硬件包络、路径/依赖配置、外部资源映射与跨设备同步边界。禁止将某一设备的路径、架构宏或实测调参默认值直接假定为跨设备通用。

---

## 1. 目标设备清单与硬件规格对比

| 维度 | `thor`（当前主评测设备） | `orin`（后续扩展目标，待接入实测） |
| --- | --- | --- |
| **接入状态** | 已就绪并完成 4DGS 全量 + 多模型 Step 1 实测 | 已登记架构差异；**尚未接入设备与实测** |
| **设备型号与架构** | NVIDIA Thor（`aarch64`，`sm_110` / CC 11.0） | NVIDIA Jetson AGX Orin（`aarch64`，`sm_87` / CC 8.7，Ampere） |
| **连接方式** | `ssh thor` | 待接入时登记 SSH 别名/主机配置（不写凭据） |
| **项目根路径** | `/data/zh/dynamic-3dgs-acceleration/gsplat-ca-bench` | 待接入时登记 |
| **软件栈与编译宏** | Driver `580.00`，CUDA `13.0`，Python `3.10.22`，PyTorch `2.12.0+cu130`；`TORCH_CUDA_ARCH_LIST=11.0` | 预期 CUDA `12.x` + PyTorch 2.x；`TORCH_CUDA_ARCH_LIST=8.7`（待核验） |
| **虚拟环境入口** | `source env.sh`（默认复用 `../4DGaussians/.venv`） | 待接入时通过 `GSPLAT_CA_BENCH_VENV` 覆写 |
| **SM 数量** | `20 SMs`（4 SMSP/SM） | `16 SMs`（64GB）/ `14 SMs`（32GB）/ `8 SMs`（NX） |
| **Max Warps & Regs / SM** | `48 warps/SM`、`65,536 regs/SM`（8 regs/thr 粒度） | `48 warps/SM`、`65,536 regs/SM`（8 regs/thr 粒度） |
| **统一 L1 + SMEM / SM** | **`256 KB`**（max SMEM `228 KB`，静态单 CTA 上限 `48 KB`，每 CTA 隐性保留 `1,024 B`） | **`192 KB`**（max SMEM `164 KB`，档位止于 `164 KB`；同 SMEM 下剩 L1 少 **`64 KB`**） |
| **硬件 Barriers & Max CTAs / SM** | `24 barriers/SM`、`24 CTAs/SM`（`bar=3` 容 `8 CTAs/SM`） | **`16 barriers/SM`**、`16 CTAs/SM`（`bar=3` 截断为 `5 CTAs/SM`） |
| **L2 Cache 容量** | **`32.00 MB`**（支持 `24 MB` persisting L2） | **`4.00 MB`**（比 Thor 小 **`8×`**） |
| **内存子系统与实测带宽** | 统一 LPDDR5X（`122.82 GiB`），实测有效片外带宽约 **`~200 GB/s`** | 统一 LPDDR5（AGX Orin 64GB 理论 `204.8 GB/s`） |
| **锁频状态** | 未锁频（`ncu` 观测 SM 频率稳定在 `~1.386 GHz`） | 待接入时记录实际 `nvpmodel` / `jetson_clocks` 模式 |
| **外部 CUTLASS 头文件** | 无独立安装（异步拷贝采用标准 SM80+ 内联 PTX `cp.async`） | 同样采用零外部依赖的内联 PTX `cp.async`（`sm_87 >= sm_80` 原生兼容） |

> 注：Thor 与 Orin 的 SM 硬件参数（Warp/Reg/SMEM 档位/Barrier）均经 CUDA 13.0 `cuda_occupancy.h` 核验；两者同属 `>= sm_80`，`mma.sync.aligned.m16n8k16`、`ldmatrix.m8n8.x4`、`bar.red.popc` 与 `cp.async` 二进制/源码级兼容。

---

## 2. 跨设备 `ncu` 硬件计数器采集口径

1. **前置纪律**：任何 GPU 计时或 `ncu` 采集前均须通过 `nvidia-smi`（或 Orin 上的 `tegrastats` / `nvidia-smi`）确认空闲，且固定使用 `--clock-control none` 并如实标注设备、频率/功耗模式与 \(N\)。
2. **统一内存 SoC 的片外流量指标差异**：
   - 在 `thor`（`sm_110` 统一内存）上，`dram__bytes.sum` 与 `dram__throughput.avg.pct_of_peak_sustained_elapsed` 返回 `n/a`；
   - 因此统一采用 **`lts__t_sectors_lookup_miss.sum × 32 B`** 作为精确穿透 L2 的片外主存流量（`Off-L2 Miss Bytes`），并与 `lts__t_bytes.sum`、`lts__t_sector_hit_rate.pct`、`lts__throughput.avg.pct_of_peak_sustained_elapsed`、`gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` 配合归因；
   - 接入 `orin` 时应先做单次探针核验其 `dram__*` 与 `lts__t_sectors_lookup_miss.sum` 可用性，保持跨设备统计口径一致。
3. **关键对比指标集**（串行与融合通用）：
   - 延迟与计算：`gpu__time_duration.sum`、`sm__throughput...`、`sm__pipe_tensor_cycles_active...`、`sm__warps_active...`
   - 访存与缓存：`l1tex__throughput...`、`l1tex__t_sector_hit_rate.pct`、`l1tex__t_sectors_pipe_lsu_mem_global_op_{ld,st}.sum`、`l1tex__t_sectors_pipe_lsu_mem_local_op_{ld,st}.sum`、`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum`、`lts__t_bytes.sum`、`lts__t_sector_hit_rate.pct`、`lts__t_sectors_lookup_miss.sum`

---

## 3. 项目外资源与大文件映射

| 逻辑名称 | 所在设备 | 实际路径 | 用途与复制/修改边界 |
| --- | --- | --- | --- |
| 基准 5 帧快照（`flame_steak_cam00_5f`） | `thor` | `inputs/flame_steak_cam00_5f.pt`（相对项目根，`116.05 MiB`） | 4DGS Raster/Deform 与多模型 \(N=111{,}525\) 对齐的权威输入；**只读不修改**；迁移 Orin 时可直接单文件拷贝该 `.pt` 复用（不入 Git） |
| 4DGS 源仓库与 venv | `thor` | `/data/zh/dynamic-3dgs-acceleration/4DGaussians` | 仅用于 `env.sh` 复用 `.venv` 与 `dump_inputs.py` 抓新快照；只读引用 |
| 4DGS 只读模型资产 | `thor` | `/data/gsplat-wide-thor-20261103/assets/4DGaussians-flame-steak/outputs/n3dv_flame_steak` | `iteration 14000`，仅用于 `dump_inputs.py`；**禁止修改或擅自跨机全量复制** |
| 4DGS 只读数据集切片 | `thor` | `/data/gsplat-wide-thor-20261103/assets/datasets/n3dv/flame_steak_4dgs_min` | 索引 `0–49` 可解码图像，仅用于 `dump_inputs.py`；只读 |

---

## 4. 跨设备工作区与 `.agents/` 同步约定

- **权威来源与同步方式**：代码与 `.agents/` 文档以 Git 仓库为权威来源；禁止依赖设备本地 `.cache/`、绝对路径或单次会话历史传递上下文。
- **分区策略**：
  - **随 Git 同步**：`csrc/`、`*.py`、`env.sh`、`.agents/`（文档、Spec、任务记录）；
  - **设备私有（不入 Git）**：`.cache/`（含 `torch_extensions` 编译产物与评测原始 JSON/CSV）、设备特定 venv；
  - **按需显式复制**：`inputs/flame_steak_cam00_5f.pt`（仅在目标设备确认需要同快照复测时显式拷贝，并校验 \(N\) 与文件大小）。
- **Orin 接入前核对清单**：
  1. 确认设备 SSH、CUDA 版本、PyTorch 版本与 `TORCH_CUDA_ARCH_LIST=8.7`；
  2. 记录功耗模式（如 `MAXN`）及是否启用 `jetson_clocks`；
  3. 拷贝只读 `inputs/flame_steak_cam00_5f.pt` 并补全本文件第 1 节中的 `orin` 列。
