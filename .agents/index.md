# gsplat-ca-bench 文档索引

## 正式文档（`docs/`）
- [项目概览、脚本实现与运行方式](docs/overview-and-usage.md)：项目定位、依赖边界、源码结构、`loader.py` / `dump_inputs.py` / `bench.py` 的实现与典型用法，以及输入快照 `.pt` 的数据契约。
- [内核变体与超参说明](docs/kernel-parameters.md)：编译期宏与 `VARIANTS` 变体表、运行期参数（`blocks`、`mode`、`candidate_aware`、`profile`）的语义、约束与典型组合。
- [Thor 基线实验结果](docs/thor-baseline-results.md)：NVIDIA Thor (`sm_110`) 上已观测的 5 帧输入快照大小分解、内核资源统计及 `tensor_v7_ca` 融合 vs 独立算子微基准数据（含测试条件与适用边界）。
- [Thor 融合 Kernel 性能瓶颈定量归因报告](docs/thor-fused-bottleneck-attribution.md)：NVIDIA Thor (`sm_110`) 上 `tensor_v7_ca` 融合收益受限问题的四阶段定量归因结果（`ptxas`、`mode=0/1/2`、`clock64()`、全量 `VARIANTS`/`blocks` 及 `ncu` 硬件计数器），钉死 L1/TEX + LSU/SMEM 争用为主瓶颈并给出优化优先级。
- [Raster 小 Batch 与 Warp 级裁剪优化设计参考](docs/raster-small-batch-warp-culling-design.md)（方向已确认 / 草案）：基于 Thor 归因报告，总结 `16×16` 单 tile 下形态 1（`8R+4D, P=1`）与形态 2（`4R+4D, P=2`）的 `batch=32` + `__ballot_sync` 椭圆裁剪优化方案、收益/风险、硬件资源硬约束、已否决替代路线及升级至更大 Tile Group 的量化准入门槛。
- [Deform MLP 数据流优化设计参考（方案 3 与方案 4）](docs/fused-kernel-deform-dataflow-options.md)（草案）：对比 Persistent 大行块 Activation-Stationary（方案 3）与单 CTA 局部 Chunk + 私有 L2 缓冲（方案 4）的执行逻辑、带宽收益、SMEM/L2 资源约束、风险边界及验证顺序。

- [Phase 1：Deform Solo（v8 方案 3 + 多精度）实验结果与 NCU 剖析报告](docs/deform-v8-solo-results.md)：NVIDIA Thor 上 3 精度（FP32/FP16/BF16）× 3 行块（M=16/32/64）9 变体的延迟、资源、5 头误差与里程碑 ncu 硬件计数器对比。
- [Phase 2：Raster Solo（v8 小 Batch + 保守椭圆裁剪）实验结果与 NCU 剖析报告](docs/raster-v8-solo-results.md)：NVIDIA Thor 上 `r8/r4 × batch=32/64` 4 变体的 5 帧延迟、硬件资源、全 5 帧 `0.00e+00` bit-exact 校验与里程碑 `ncu` 硬件计数器对比。
- [Phase 3 & 4：v8 重新 Fuse、联合资源调优、协同 `8D` 与 NCU 剖析综合报告](docs/fused-v8-results.md)：NVIDIA Thor 上 Static vs. Persistent 双调度对比、57 组融合配置（含 Phase 3 P0 14 组与 Phase 4 `4R+4D` 6 组 + 协同 `8R+8D` / `4R+8D` 14 组，FP16 总冠军 **`3.448 ms` / `1.982×`**、FP32 无损冠军 **`3.954 ms` / `1.728×`**、`4R+4D` FP32 新纪录 `4.173 ms`、Solo Deform 新纪录 `2.311 / 1.731 ms`）与 15 代表变体完整 `ncu` 硬件归因。
- [v8 融合 Kernel 设计准则、硬件资源权衡与跨负载/跨架构演进分析](docs/fused-v8-design-principles-and-scaling.md)：整合 Phase 3 与 Phase 4 全量 57 组配置与 15 组 `ncu` 实测，复盘 Solo 直接 Fuse 净收益边界、Thor（`sm_110`）硬件包络与 4 级约束优先级（含 `28 KB` L1 下界与 `kColSplit` vs `kRowSplit` 实锤）、5 步 Tradeoff 方法，以及大点数/深 MLP/Jetson Orin（`sm_87`）演进方案。
- [Phase 4：Backbone FP32 严格无损 `4R+4D` 补测与协同 `8R+8D` / `4R+8D` 融合剖析报告](docs/fused-v8-fp32-4r4d-and-d8-results.md)：NVIDIA Thor 上 6 组 `4R+4D` FP32 补测（刷新 `4R+4D` 至 `4.173 ms`）、14 组协同 `8D`（`kRowSplit` vs `kColSplit`，`bar=3`，刷新 Solo Deform 至 `2.311 / 1.731 ms`）评测与 7 变体 `ncu` 硬件归因对比。

## 实现与实验规范（`specs/`）
- [融合 Kernel 性能瓶颈归因实验 Spec](specs/fused-kernel-bottleneck-attribution.md)（已执行，结果见 [Thor 融合 Kernel 性能瓶颈定量归因报告](docs/thor-fused-bottleneck-attribution.md)）：面向 Thor (`sm_110`) 上 `tensor_v7_ca` 融合收益受限问题的四阶段定量归因实验方案，覆盖静态资源包络/Spill（维度 A）、Raster 长尾与木桶空等（维度 B）及微架构动态争用（维度 C）。
- [独立算子优化与重新融合实施方案 Spec](specs/solo-optimize-and-refuse.md)（已执行完成）：Fusion-Ready 契约驱动的“先 Deform solo（方案 3 + 多精度性能/质量评估）→ 后 Raster solo（模板化小 Batch + 椭圆裁剪）→ 双调度开关重新 fuse 与联合调参”分阶段实施方案与多文件模块布局。

## 任务记录（`tasks/`）
- [Phase 0 & Phase 1：评测增强与 Deform Solo 多精度实现](tasks/deform-solo-phase0-1.md)（已完成）：将 Spec 阶段 0 与阶段 1 拆解为 6 个可独立验证子阶段并持续跟踪修改、评测结果与阻塞状态。
- [Phase 2：Raster Solo 模板化小 Batch + 保守椭圆裁剪实现与评测](tasks/raster-solo-phase2.md)（已完成）：将 Spec 阶段 2 拆解为 5 个可独立验证子阶段，跟踪 `raster_b32_device.cuh` 实现、4 变体 bit-exact / 资源门禁验证与里程碑 `ncu` 剖析。
- [Phase 3：v8 重新 Fuse 与联合资源调优](tasks/refused-v8-phase3.md)（已完成）：完成 Static/Persistent 双调度融合外壳、23 组 Occupancy-带宽高价值网格调优与 5 变体里程碑 `ncu` 剖析并沉淀报告。
- [Phase 4：FP32 无损 `4R+4D` 补测与协同 `8R+8D` / `4R+8D` 融合探索](tasks/fp32-4r4d-and-d8.md)（已完成）：补测 `4R+4D` FP32 更高 `CTA/SM` 配置，并实现与评测 `8` Deform Warps 协同共享单份 `DeformScratch` 的 `8R+8D` / `4R+8D` 融合内核及 `ncu` 归因。
