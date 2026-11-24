# gsplat-ca-bench 文档索引

- [项目概览、脚本实现与运行方式](docs/overview-and-usage.md)：项目定位、依赖边界、源码结构、`loader.py` / `dump_inputs.py` / `bench.py` 的实现与典型用法，以及输入快照 `.pt` 的数据契约。
- [内核变体与超参说明](docs/kernel-parameters.md)：编译期宏与 `VARIANTS` 变体表、运行期参数（`blocks`、`mode`、`candidate_aware`、`profile`）的语义、约束与典型组合。
- [Thor 基线实验结果](docs/thor-baseline-results.md)：NVIDIA Thor (`sm_110`) 上已观测的 5 帧输入快照大小分解、内核资源统计及 `tensor_v7_ca` 融合 vs 独立算子微基准数据（含测试条件与适用边界）。
