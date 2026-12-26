# FT1 · 主干实现和开发结果

2026-12-26 UTC · [设计](FT1-design.md) · [训练约定](FT1-training.md) · [选择方法](FT1-dev.md) · [选型](FT1-selection.md) · [旧版封存](FT0-snapshot.md) · [源码](../tools/physon_amd/v4_ft/) · [清单](../results/amd_v04_ft/SHA256SUMS)

## 全 Transformer 覆盖哪些计算

|学习模块|输入和交互方式|参数数|
|---|---|---:|
|物元历史|每个物元最近 16 帧按时间位置编码，4 头宽 32，当前行查询整个可见窗口|9,888|
|键的材料响应历史|每根键从最近 16 个已测帧取 8 个时点，2 头宽 16，推演中不添加虚构观测|2,464|
|当前状态投影|每个子步的位移、速度、支撑和驱动，投影到宽 32|288|
|区域内空间注意力|100 个 4×4 父块，各自按实时连通分量隔离后做 4 头自注意力|8,544|
|物元邻域注意力|1,600 个物元，每个物元只查询自己和最多 20 个存活邻居，物理键特征调制注意力|8,592|
|无向键解码器|15,130 条候选键独立查询自身及两个端点，交换端点不改变标量输出|13,284|
|合计|全域共享，权重从零训练|43,060|

时间层只计算单层因果自注意力的最后一行，所需的全部键和值来自当前及以前。区域自注意力发生在物元邻域 Q、K、V 投影之前。键解码器也在查询投影前注入对称端点上下文。各注意力模块均有残差、归一化与前馈子层。旧版卷积、显式 D 读出、Tiny、局部精算头、材料判决硬替换和事后力修正都不参与新模型推进。历史测量中仍有速度、相邻帧损伤增量及根据已知软化关系推算的物理提示。网络学习参数，几何、正值映射、作用反作用、阻尼、外部驱动、积分和不可逆停力沿用明确物理约束。

[模型实现](../tools/physon_amd/v4_ft/transformer4.py) · [输入与物理关系](../tools/physon_amd/v4_ft/physics4.py) · [自主推进](../tools/physon_amd/v4_ft/world4.py)

## 训练、隔离和成本

- 重新校验 44 份非测试物理来源。512 个训练和 64 个开发构型各有 8 个监督时刻，另外保留校准与释放来源。读取当前之前的运动和损伤，教师强制快照只在训练使用。正式轨迹从起点起只看自主状态。通过两个固定缓冲区限制并行写盘。共 36 个特征分片，约 6.9 GiB。
- [同批训练基准](../results/amd_v04_ft/profile/profileFT_201.json)使用 512 个不同窗口，128 个预热、384 个计时。H 以批量 8、16、32 回放分别约 924、1,016、1,004 窗口/秒。C 在批量 16 时约 1,011 窗口/秒。相同样本的常规与图回放损失轨迹平均相对差均低于 0.02%。选择批量 16。实际训练率与显存见[逐模型记录](../results/amd_v04_ft/tables/fit.csv)。
- 首次预检和首次修复都遇到 KeyError，评分引用的速度未纳入分片读取或合批。两次记录分别保留在 [interface](../results/amd_v04_ft/interface/queue.json) 和 [interface-r1](../results/amd_v04_ft/interface-r1/queue.json)。最终统一评分字段，增加加载回归。模型没有收到真实速度，起点速度由位置后向差分估计。无训练任务因此重跑。
- [最终接口核对](../results/amd_v04_ft/interface-r2/checkFT_201.json)在 H 和 C 两种读出、早晚两个起点测试。改写未来数据不改变输出。对记录组大幅改变提交门槛，运动逐值不变。强制断键的当步运动相同，下一步失效键传力严格为零。分别限制物元时间、材料时间、区域与邻接注意力都能改变第一步刚度、受力与速度。该检查只能说明模块参与了转移。指定开发对照中 B16 与 B64 的 32 子步输出逐值一致，B64 整段重复也逐值一致。正式推演采用 B64、确定性 FP32。

## 开发观察

在 H 和 C 各 4 个开发种子上，C 的平均代价 0.87589 优于 H 的 0.88017。扩大到 16 个正式种子后，另按相同初始化、相同窗口顺序训练两个 8 种子的限制组。以下只用共同的 101–108 号种子，取原 64 个开发构型，每个模型分别由校准集选择提交点。

|模型|19 帧起点末帧位置|19 帧末帧 F1|32 帧起点末帧位置|32 帧末帧 F1|综合代价|
|---|---:|---:|---:|---:|---:|
|完整 C|0.020829|0.29668|0.010935|0.81269|0.87739|
|限制两条时间历史|0.020871|0.29645|0.010952|0.81170|0.87851|
|限制区域和邻居消息|0.021017|0.29220|0.011029|0.81103|0.88314|

开发差异很小，尤其是时间侧。受限时间组仍有当前帧的因果速度和损伤提示，受限空间组保留本键对端点读取。这些结果不能作为跨构型泛化结论。完整评估必须用后续独立面板。[校准扫描](../results/amd_v04_ft/tables/calibration.csv) · [开发数据](../results/amd_v04_ft/tables/dev.csv) · [40 个检查点与策略锁](../results/amd_v04_ft/frozen.json)

## 复核入口

在仓库根目录运行 `python -B tools/physon_amd/v4_ft/verify4.py` 校验内容和开发选择。再运行 `python -B tools/physon_amd/v4_ft/test_ft.py` 做全图 CPU 合成回归。原云端工作目录 `/opt/explorations/runs/physon-v04-ft-20261226`，持久目录 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v04_ft_20261226`。按 [P3.3R](P33R-reproduction.md) 保留只读路径，另以 PR、SR 指向旧工作和数据目录，使用全新 W、S。不得覆盖既有结果。Python 搜索路径最前加入新 src。使用相同项目调度器和 GPU 锁。以下队列遵循 [P3.2 的 queue 定义](P32-reproduction.md)，新运行用修复后的最终源码，不重演失败。

```bash
python -Bu src/inputs4.py
queue pack-one packFT:0:10 1
queue pack-pipe packFT:8:6 1
queue pack packFT:1:6,packFT:2:6,packFT:3:6,packFT:4:6,packFT:5:6,packFT:6:6,packFT:7:6 2
python -Bu src/lock4.py packed
queue profile profileFT:201:47 1
export FT_TRAIN_GROUP=screen
queue screen trainH:201:80,trainH:202:80,trainH:203:80,trainH:204:80,trainC:201:81,trainC:202:81,trainC:203:81,trainC:204:81 8
queue interface-r2 checkFT:201:50 1
queue screen-eval validateC:201:60,validateC:202:60,validateC:203:60,validateC:204:60,validateH:201:59,validateH:202:59,validateH:203:59,validateH:204:59 8
export FT_TRAIN_GROUP=fit
queue fit trainC:101:86,trainC:102:86,trainC:103:86,trainC:104:86,trainC:105:86,trainC:106:86,trainC:107:86,trainC:108:86,trainC:109:86,trainC:110:86,trainC:111:86,trainC:112:86,trainC:113:86,trainC:114:86,trainC:115:86,trainC:116:86 8
export FT_TRAIN_GROUP=ablate
queue ablate trainCself:101:83,trainCself:102:83,trainCself:103:83,trainCself:104:83,trainCself:105:83,trainCself:106:83,trainCself:107:83,trainCself:108:83,trainCnow:101:83,trainCnow:102:83,trainCnow:103:83,trainCnow:104:83,trainCnow:105:83,trainCnow:106:83,trainCnow:107:83,trainCnow:108:83 8
export FT_TRAIN_GROUP=fit
queue fit-eval validateC:101:62,validateC:102:62,validateC:103:62,validateC:104:62,validateC:105:62,validateC:106:62,validateC:107:62,validateC:108:62,validateC:109:62,validateC:110:62,validateC:111:62,validateC:112:62,validateC:113:62,validateC:114:62,validateC:115:62,validateC:116:62 8
export FT_TRAIN_GROUP=ablate
queue ablate-eval validateCself:101:62,validateCself:102:62,validateCself:103:62,validateCself:104:62,validateCself:105:62,validateCself:106:62,validateCself:107:62,validateCself:108:62,validateCnow:101:62,validateCnow:102:62,validateCnow:103:62,validateCnow:104:62,validateCnow:105:62,validateCnow:106:62,validateCnow:107:62,validateCnow:108:62 8
python -Bu src/summarize4.py
python -Bu "$PX/src/budgetx.py"
```

保留 [train4.json](train4.json) 与四份 FT0、FT1 协议文档于 protocol，清单以 frozen.json 的 programs 为准。共 13 阶段，含 2 个失败预检，合计 1.45790 GPU 小时。该目录的账户只包含准备、训练、校准和开发评估，正式确认轨迹在独立阶段记账。
