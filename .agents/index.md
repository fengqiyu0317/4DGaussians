# gsplat-ca-bench 文档索引

> **读取指引**：新会话或跨设备接手时，先读本索引定位主题，再按需进入 6 份核心活文档与活跃 Spec/Task；历史阶段报告与全量原始数据表均已归档至 `docs/archive/`，仅在需要溯源细节时按需查阅。

## 核心正式文档（`docs/`）
- [端到端集成、参数解码与推荐 Kernel 使用指南](docs/integration-and-usage-guide.md)（外部调用首选入口）：最小依赖边界、变体命名 Token 与逐层精度语义解码、精选高性能推荐变体清单、4DGaussians / E-D3DGS 端到端跨帧渲染集成模板与工程边界、新增配置与测试支持边界。
- [项目代码仓库概览与运行方式](docs/repo-overview.md)（设备无关）：项目定位、依赖边界、模块目录与符号、`.pt` 快照及多模型合成输入契约、通用评测与 `ncu` 命令。
- [跨设备环境、硬件规格与资源映射](docs/environments.md)：`thor`（`sm_110`，已就绪）与 `orin`（`sm_87`，待接入）的硬件包络对比、统一内存 `ncu` 采集口径、外部资产路径映射与跨设备同步约定。
- [Rasterization 基线、瓶颈分析、优化方案与实测结果](docs/raster-analysis-and-optimization.md)：三模型共享的 `16×16` RGB+D 光栅化负载画像、原 v7 瓶颈、v8 小 Batch + `__ballot_sync` 椭圆裁剪 + `Fusion-Ready` 方案、Thor 实测与 Orin 适配要点。
- [多模型 Deform 计算流程、基线结果、瓶颈分析与优化方案](docs/deform-models-and-optimization.md)：`4DGaussians`、`E-D3DGS`、`Deformable-3D-Gaussians`（Blender `D8/W256`）三模型计算流横向对比、4DGS v8 优化全貌、E-D3DGS / D3DGS Serial 基线与 `ncu` 片外带宽墙归因（已完备覆盖 4DGS / E-D3DGS / Deformable-3D-Gaussians 全量 Serial vs Fused 实测与 `ncu` 瓶颈归因）。
- [Deform + Raster Colocation 参数配置、硬件约束与优化准则](docs/colocation-design-and-principles.md)：编译/运行期参数体系、4DGS Colocation 里程碑、资源守恒律与 4 级优化优先级、5 步 Tradeoff 方法、Thor vs Orin 硬件包络及多模型 Colocation 路线推演与 Stage 3–4 实测闭环。

## 实现规范（`specs/`）
- **Stage 1–4 已完成（Stage 5 Orin 待接入）**：
  - [多模型 Deform + Raster Colocation 架构设计与推进方案 Spec（4DGS / E-D3DGS / D3DGS）](specs/multi-model-colocation-design.md)（Thor Stage 1–4 已闭环：E-D3DGS `4R+4D c6` `4.692 ms` `1.281×`、D3DGS `4R+8D c3` `7.615 ms` `1.114×` vs `mode=3`）
- **已完成**：
  - [多模型 Deform 计算流拓展与串行/融合瓶颈评估 Spec（E-D3DGS & Deformable-3D-Gaussians）](specs/multi-model-deform-serial-vs-fused-eval.md)（已完成）
  - [融合 Kernel 性能瓶颈归因实验 Spec](specs/fused-kernel-bottleneck-attribution.md)（已完成）
  - [独立算子优化与重新融合实施方案 Spec](specs/solo-optimize-and-refuse.md)（已完成）

## 任务记录（`tasks/`）
- **阶段已完成（Orin Stage 5 待接入）**：
  - [多模型 Deform + Raster Colocation 实现与实测（Stage 1–4，Thor `sm_110`）](tasks/multi-model-colocation-impl.md)（已完成 Thor Stage 1–4 全部实现、门禁校验、5 帧 CUDA Graph 实测与 `ncu` 归因）
- **已完成**：
  - [多模型 Deform 计算流拓展与串行/融合瓶颈评估](tasks/multi-model-deform-eval.md)（已完成：全量 Serial vs Fused 实现、验证、`ncu` 归因与 Colocation 推演）
  - [Phase 0 & Phase 1：评测增强与 Deform Solo 多精度实现](tasks/deform-solo-phase0-1.md)
  - [Phase 2：Raster Solo 模板化小 Batch + 保守椭圆裁剪实现与评测](tasks/raster-solo-phase2.md)
  - [Phase 3：v8 重新 Fuse 与联合资源调优](tasks/refused-v8-phase3.md)
  - [Phase 4：FP32 无损 `4R+4D` 补测与协同 `8R+8D` / `4R+8D` 融合探索](tasks/fp32-4r4d-and-d8.md)

## 历史归档与原始实验报告（`docs/archive/`）
> 以下旧版 4DGS 单模型阶段文档、设计草案与全量网格表均已完整保留归档，核心结论已提炼整合至上方 6 份正式文档：
- 仓库与参数旧版：[archive/overview-and-usage.md](docs/archive/overview-and-usage.md)、[archive/kernel-parameters.md](docs/archive/kernel-parameters.md)、[archive/thor-baseline-results.md](docs/archive/thor-baseline-results.md)
- 瓶颈归因与设计草案：[archive/thor-fused-bottleneck-attribution.md](docs/archive/thor-fused-bottleneck-attribution.md)、[archive/raster-small-batch-warp-culling-design.md](docs/archive/raster-small-batch-warp-culling-design.md)、[archive/fused-kernel-deform-dataflow-options.md](docs/archive/fused-kernel-deform-dataflow-options.md)
- Phase 1–4 原始实验明细：[archive/deform-v8-solo-results.md](docs/archive/deform-v8-solo-results.md)、[archive/raster-v8-solo-results.md](docs/archive/raster-v8-solo-results.md)、[archive/fused-v8-results.md](docs/archive/fused-v8-results.md)、[archive/fused-v8-fp32-4r4d-and-d8-results.md](docs/archive/fused-v8-fp32-4r4d-and-d8-results.md)、[archive/fused-v8-design-principles-and-scaling.md](docs/archive/fused-v8-design-principles-and-scaling.md)
