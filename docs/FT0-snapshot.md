# 架构切换前的封存与恢复

2026-12-26 UTC。从 v0.4 开始，主实验改为全 Transformer 物理演化器。原始 P3.3R 固定在 [2dbba86](https://github.com/fxilflabur/phyworldmodel/commit/2dbba86a7cfa2246466e16cf73cfdcaa71d87753)，保留 v0.3/physon-amd 分支和带注释的 [封存标签](https://github.com/fxilflabur/phyworldmodel/tree/archive/physon-amd-p33r-before-transformer-20261226)。新实验不覆盖旧输入、配置、权重或测试原件。

|旧配置|保存的内容|
|---|---|
|D 主干|AP 编码和差分历史模块，早晚起点均用 D + 全域 Tiny 回写|
|早起点增强|第 19 帧起算，每子步按风险取 256 条，用 A3 加入邻接键和固定粗信息|
|晚起点增强|第 32 帧起算，按先前真实损伤反推可测键的阈值，其他键保持 D 原决策|
|训练链|101 至 116 共 16 个种子。每个含 AP、D、刚度与风险及 A3 组合头、门槛和释放修正，合计 64 份文件|

原始数据、冻结策略、权重哈希、评估代码、统计表和复核方法分别见 [旧版总览](P3-status.md)、[权重锁](../results/amd_v03_p33r/seal.json)、[验收报告](P33R-acceptance.md) 和 [复验步骤](P33R-reproduction.md)。

- Git 完整历史包为工作区 `archives/physon-amd-p32-20261226/physon-amd-2dbba86a7cfa.bundle`，SHA-256 为 `7cf994bfb1b81cc32d997da9f21682300f9ac3ec4a1774d9a6566552e2cf4e6f`。本次重新核验了 Git 引用、完整性与字节校验值。
- 模型包为工作区 `archives/physon-transformer-20261226/p33r-weights-2dbba86.zip`，云端副本在 `/mnt/sfs_turbo/explorations/archives/physon-amd-p33r-2dbba86/`。SHA-256 为 `04ef3b9e024d564e24c20422546747aac85761050badd03f0e371b7d35cfd491`。本地和云端均逐项比对了 64 个文件与锁。包中另含原 seal.json。权重不提交 Git。
- 如需回看，先在新目录检出 `git switch --detach 2dbba86a7cfa2246466e16cf73cfdcaa71d87753` 对应的版本，或用完整历史包克隆到独立目录。将模型包解到独立 S 目录，按原运行目录设置 PR、SR 与前序依赖。保留本机配置、云端原始数据和旧版工作目录。仅有权重包无法重建全部前序数据。
