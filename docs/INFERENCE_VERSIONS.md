# 普通 v13 与 gsplat tensor_v7_ca

这两条推理路线共享场景、HexPlane、Deform MLP 和 profile 校验代码。
普通 v13 是 ABI-v12 Raster prepass + mixed remainder、原生 HexPlane Graph
与 fused feature reduction 的组合；gsplat 采用 `tensor_v7_ca`，原生 HexPlane
双槽 Graph、device-v7 Tensor Core MLP 和 candidate-aware 任务配对。
gsplat 入口不启用普通路线的 Raster prepass 或 fused feature reduction。

本页描述固定配置的融合入口。需要用自己的兼容场景和 checkpoint 进行基础渲染时，
请使用 [scripts/render.py 通用渲染指南](GENERAL_RENDERING.md)；其串行／双流模式不要求
本页的固定场景 profile。通用入口与两版融合入口同时保留。

## 目录与范围

| 目录 / 文件 | 内容 |
| --- | --- |
| `gaussian_renderer/tacker_pipeline.py` | Tacker 公共导入入口，保留原有渲染器、配置和版本接口 |
| `gaussian_renderer/tacker/full_mlp.py`、`hexplane_graph.py` | v13 和 gsplat 共用的 MLP 权重缓存、形变任务、残差处理和 HexPlane CUDA Graph 槽 |
| `gaussian_renderer/tacker/mlp_contracts.py` | 两条路线共用的完整 MLP 候选配置，以及 Graph 配置的校验 |
| `gaussian_renderer/tacker/overlap_v13.py`、`tensor_tail.py` | 普通 v13 的 Raster prepass、与形变重叠执行的调度和原生 ABI-v12 混合内核调用 |
| `gaussian_renderer/tacker/legacy/` | v1–v4 输出头实验、v5 eager 执行、早期版本的逐帧调度、v6–v11 内核选择及子组诊断、schema-v1 配置校验 |
| `gaussian_renderer/tacker/scheduler.py` | 双槽逐帧主循环、首末帧处理与双流回退 |
| `gaussian_renderer/tacker/deformation_schedule.py`、`raster_schedule.py` | 提交整帧形变、Graph 或 eager 形变前缀及后缀，安排 Raster prepare、prepass、mixed 和末帧光栅化 |
| `gaussian_renderer/tacker/cuda_resources.py` | CUDA 流、事件、帧槽和 Green Contexts 的创建、同步与释放 |
| `gaussian_renderer/tacker/schedule_diagnostics.py` | CUDA 时间线、阶段重叠时长、JSONL 输出与执行次数校验 |
| `gaussian_renderer/tacker/registry.py`、`profiles.py`、`support.py` | 按候选配置选择版本、验证 profile、检查模型与设备。公共约定在 `contracts.py`，离线性能证据校验在 `selection.py`，共享张量与输出处理在 `tasks.py` |
| `gaussian_renderer/gsplat_backend.py`, `gsplat_mixed.py` | gsplat 接口与融合调度 |
| `scene/`, `arguments/`, `utils/` | 场景、模型、配置和公共工具 |
| `tacker_ext/` | MLP、HexPlane、头文件、Python 绑定及构建 |
| `submodules/depth-diff-gaussian-rasterization/` | 已纳入主仓库的光栅化及 mixed CUDA 源码 |
| `submodules/simple-knn/` | 已纳入主仓库的近邻扩展 |
| `gsplat_mixed_ext/` | gsplat mixed kernel、JIT 构建及核心测试使用的对照实现 |
| `profiles/` | sm86、sm87 的 Graph qualification 配置 |
| `scripts/render_versions.py` | 两版共用的可移植图像导出入口 |
| `scripts/render.py` | 通用场景的串行／双流渲染及图片、视频导出 |
| `scripts/build_inference_extensions.sh` | 两种设备架构的扩展构建入口 |
| `tests/run_core_tests.py` | 明确选择核心测试，避免运行本地留存的旧实验测试 |

两份现行配置都包含 `serial`、`two_stream` 和 `full_mlp_overlap_graph_pb0`，
推理时选中 `full_mlp_overlap_graph_pb0`。旧实验配置中的位置头候选
`legacy_pos_l1` 由 `tacker/legacy/heads_v1_v2.py` 校验和执行。

复现实验时，源码快照应同时包含 `gaussian_renderer/tacker_pipeline.py` 和整个
`gaussian_renderer/tacker/`。旧实验脚本里只针对 `tacker_pipeline.py` 记录的
SHA-256，在拆分后的工作区只覆盖导入入口。

本文介绍现成数据与 checkpoint 的两版推理；训练和必要的数据准备工具已恢复，
使用方法见[训练指南](TRAINING.md)。benchmark、实验协议与启动器、NCU 分析和
旧报告仍取消 Git 跟踪；原工作区保留这些文件，并通过 `.gitignore` 防止再次误提交。
运行入口不依赖服务器用户名、绝对实验路径、Git 子模块元数据或旧实验的 `.so`。
共用 CUDA 扩展中的历史 ABI、兼容符号和测试对照实现保留，未通过删函数改变内核。

## 安装

需要 Linux / WSL2、Python 3.10 或兼容版本、CUDA toolkit（含 `nvcc`）、C++
编译器，以及与设备/驱动匹配的 CUDA PyTorch 和 torchvision。已记录的历史
环境包括 RTX A6000 的 PyTorch 2.4.1 + CUDA 12.4，以及 Jetson Orin 的
PyTorch 2.8.0 + CUDA 12.6；这是历史环境说明，不是本次重新验证的安装结果。

先为你的平台安装匹配的 PyTorch/torchvision，尤其 Jetson 应使用匹配其
JetPack 的构建。然后在仓库根目录运行：

```bash
python3 -m pip install -r requirements-inference.txt
python3 -m pip install --no-build-isolation -r requirements-gsplat.txt

# 二选一；不要在同一 Python 环境混用不同架构的已编译扩展。
bash scripts/build_inference_extensions.sh sm_87  # Jetson AGX Orin
# bash scripts/build_inference_extensions.sh sm_86  # RTX A6000
```

不需要 `git submodule update`。目录名 `submodules` 保留以兼容现有 include
和构建路径，Git 中这些目录已是普通文件。GLM 仅保留编译必需的头文件与许可。
使用上述 Python 扩展构建脚本；历史 CMake 目标未作为本次发布构建入口验证。

`requirements-inference.txt` 不替换已有 PyTorch；仅使用这里的依赖文件，
原工作区留存的旧训练 `requirements.txt` 不属于当前发布版本。
`MAX_JOBS` 默认为 2，可按机器内存调整。运行前确认选中的 GPU 空闲；脚本
不会自动抢占进程、修改驱动或锁定 GPU 频率。系统驱动/用户库需已兼容。

## 数据、checkpoint 与 qualification

本仓库不包含数据集或模型。需要准备 DyNeRF/Neu3D 格式数据，以及同一次训练的：

```text
MODEL/
  point_cloud/iteration_14000/
    point_cloud.ply
    deformation.pth
    deformation_table.pth     # 如果原 checkpoint 存在，请保留
    deformation_accum.pth     # 如果原 checkpoint 存在，请保留
```

新入口通过显式 `--config` 读取网络/场景参数，不读取旧 `cfg_args` 中的机器路径。
默认配置是 `arguments/dynerf/flame_steak.py`。请使用与 checkpoint 一致的配置。

| 配置 | 设备与工作负载 |
| --- | --- |
| `profiles/flame_steak_sm87.qualification.json` | Orin / sm_87 |
| `profiles/flame_steak_sm86.qualification.json` | NVIDIA RTX A6000 / sm_86 |

两份配置都绑定 `flame_steak`、iteration 14000、111525 个高斯、1352×1014、
`full_mlp_overlap_graph_pb0`。配置保留原有资源约束，`deployment.enabled` 为
`false`，仅用于显式 qualification 执行。移除旧候选后已重新计算配置哈希。
v13 导出图像时按每帧相机的实际宽高执行，`execution.json` 的
`view_resolutions` 按输出顺序记录尺寸。原生 Tacker 普通渲染允许场景名、checkpoint
迭代数和高斯点数与 profile 中的测量记录不同。使用这份 profile 做性能或画质对比时，
实验入口会核对这三项，并逐帧核对分辨率。使用旧版光栅化扩展渲染小图时，
如果提示 `rebuild the rasterizer extension`，请用当前源码重新构建光栅化扩展，
以支持一个 Raster CTA 处理两个以上 Deform tile。GPU 名称/架构或重新编译后的资源不匹配时仍会触发兼容性检查；
不要为了启动而手改哈希、开启 deployment 或移除检查。要报告其他场景或设备的
qualification 结果，需要针对该条件重新验证；本精简版不包含实验配置生成与准入工具。
旧的 `tacker_profiles/raster_head_sm86.json` 已取消 Git 跟踪并保留在原工作区，
运行代码不再自动读取它。`load_tacker_profile()` 必须显式传入配置路径或
`profile_override`；两者均缺失时会报告错误。直接使用底层 `TackerRenderer`
而不传配置时，会按原有回退机制执行并暴露缺少配置的原因，不会启用融合。
`scripts/render_versions.py` 仍要求 `--profile`，两版使用上述配置的命令不变。
核心测试从发布的 Graph 配置生成内存测试数据，不依赖旧模板，也不改写配置文件。

## 运行两条路线

以下路径是示例，替换为实际目录。共享机器先检查负载并选定空闲 GPU。
Jetson 的代码、输出、临时目录和缓存应放在可写数据盘；入口把运行缓存置于
`--output/cache`。`--output` 必须是新的目录，且位于模型与数据目录之外。

```bash
# 普通 v13：显式 ABI-v12 + fused reduction + full_mlp_overlap_graph。
python3 scripts/render_versions.py \
  --variant v13 \
  --profile profiles/flame_steak_sm87.qualification.json \
  --model /data/models/flame_steak \
  --source /data/datasets/flame_steak \
  --config arguments/dynerf/flame_steak.py \
  --device 0 --frames 50 --output /data/runs/v13

# gsplat：显式 tensor_v7_ca，physical_blocks=0，candidate pairing 开启。
python3 scripts/render_versions.py \
  --variant gsplat_ca \
  --profile profiles/flame_steak_sm87.qualification.json \
  --model /data/models/flame_steak \
  --source /data/datasets/flame_steak \
  --config arguments/dynerf/flame_steak.py \
  --device 0 --frames 50 --output /data/runs/gsplat_ca
```

A6000 使用 sm_86 配置及其对应构建。`--device` 接受一个 CUDA 设备编号或 UUID。
命令加 `--dry-run` 可离线检查版本、profile、环境开关和输出路径，不需要
PyTorch，不创建输出，不执行 GPU 工作。至少渲染两帧才能覆盖 mixed 阶段。
正式执行前会清理继承的 `TACKER_*` 实验开关，以固定这两种配置。

输出包括 `renders/*.png`、`plan.json` 和成功后才生成的 `execution.json`。
后者记录 qualification 文件哈希、版本、环境、Graph/mixed 执行次数。
发生 fallback、Graph 未执行或帧数不符时直接报错；失败目录可能含部分图片，
没有 `execution.json` 就不是完整成功。入口不计算 FPS，逐帧导出带有 CPU
传输与编码开销，不能用其墙钟耗时评价融合性能。

两版均使用上面的显式 qualification 入口，不能把 disabled profile 当作
enabled 部署配置使用。通用 `scripts/render.py` 显示单次循环 FPS，但没有正式性能实验的
预热、重复和配对控制；本发布版本不包含 benchmark 工具。如另行开展性能实验，
仍需确认实际命中 `full_mlp_overlap_graph` 与对应 profile，并区分 Graph / eager。

## 验证

不使用 GPU 的核心回归（入口、参数、渲染调度、Graph、任务配对、ABI 与验证）：

```bash
python3 tests/run_core_tests.py
```

不要在留有旧文件的工作区对整个测试目录做无筛选的 discovery；显式测试入口
只选取随仓库发布的测试，在原目录和新克隆中使用同一组文件。
CUDA 数值测试保留于根目录及扩展测试目录；gsplat 对照用的 device-v7 独立源码
放在 `tests/cuda/`，可在当前设备编译，不要求旧服务器上的封存库。
构建参考库和 GPU 测试方法见 [核心测试说明](../tests/README.md)。
CPU 检查不代表完成 GPU 编译、数值/画质验证或性能复测。

## Git 与本地数据

`.gitignore` 排除历史实验代码与报告、实验结果、NSight 文件、模型、数据、缓存、
编译产物和 notebook 自动备份。取消跟踪的文件仍保留在原工作区，核心测试采用
明确文件清单以隔离它们。普通 Git 提交不会删除历史提交里的大文件；本次不重写历史。
许可证和原始文件头随源码保留，详见根目录 `THIRD_PARTY_NOTICES.md`。
