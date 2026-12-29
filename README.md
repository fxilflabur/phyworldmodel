# phyworldmodel

## Physon FT24–26 · 多材料反演、受损细分与断裂风险

**[两轮总验收](docs/FT24-26-results.md)** · [FT24R 核心结果](docs/FT24-results.md) · [细网格联测与修正](docs/FT24-transfer-results.md) · [前一轮 FT21–23](docs/FT21-23-results.md)

同一试件的材料只换编号，预测的力、运动和断裂应该相同。FT24 使用无行号的材料集合 Transformer，FT24R 复用原始图像做第二次物理残差校正。采用两段式材料求和后，新增 10,752 组试件与种子组合在两种后续动作下都未测到重编号差异。

![同一试件交换材料编号的独立演示](docs/assets/ft24-order.png)

| 方向 | 主要证据 | 仍有限制 |
|---|---|---|
| [FT24 与 FT24R](docs/FT24-results.md) | 三材料和未见四材料加长组，相对同缺键均匀组成位置误差低 40.69%、49.38%。校正后，普通与改组二元相对旧排序低 5.93%、5.82% | 首轮普通二元替换失败。重命名一致不能证明估计一定准确 |
| [FT25](docs/FT25-results.md) 与 [FT25M](docs/FT25M-results.md) | 相对重演末 16 步，基础与加长位置误差低 49.77%、48.63%。[多材料联测](docs/FT24-transfer-results.md)保留独立的反演对照 | 仍为全程细网格预测误差的 2.48、2.99 倍 |
| [FT26 与 FT26R](docs/FT26-results.md) · [FT26S](docs/FT26S-results.md) | 未见加长切口的新断裂时空 F1 从 0.71707 到 0.77827，动态错传降低 22.48% | 概率校准与真实施力需分开。相对强固定分支的优势仍不确定 |

学习模块均为 Transformer。几何、接触、积分、守恒投影和断裂提交保留为显式算子。全部结果来自已知几何和标定探测的合成试件。公开资料可直接复算，模型权重和原始数据单独保存。

~~~sh
python -B -X utf8 tools/physon_amd/v4_joint26/verify_all.py
~~~

[FT24 运行](docs/FT24-runtime.md) · [FT25 运行](docs/FT25-runtime.md) · [FT26 运行](docs/FT26-runtime.md) · [首轮与校正计分表](results/amd_v04_equivariance24/tables/) · [精度复核](results/amd_v04_equivariance24/precision/)

## Physon FT21–23 · 连续物理状态、事件检测与断裂时间

**先看 [研究结论与使用建议](docs/FT21-23-results.md)。** 从第 80 步保存的预测状态继续加载，恢复与连续运行逐值一致。原 FT10 栈道从卸载到第 100,000 步才首次通过静置窗口，继续 1,000 步确认。静止位姿几乎一致的两块板，旧断键图不同，再次加载时响应也不同。持久记忆由物理状态承载。

| 方向 | 已验证结果 | 证据和边界 |
|---|---|---|
| 连续观测 | 常规第二次事件检出率从 61.23% 提高到 88.53%。新错位复核将无扰误报率从 98.24% 降至 2.34% | [FT21 与首轮](docs/FT21-23-primary.md) · [FT21S](docs/FT21S-results.md)。高噪声下仍有大量漏判，连续缺测退化 |
| 损伤续推 | 10,752 份状态重建后逐值一致，基础与加长位置误差降低 4.58% 和 6.02%，低于 10% 目标 | [静置、能量及再加载](docs/FT22-skywalk.md) · [额外观测复核](docs/FT22R-23R-results.md)。中途换网格不等于从头使用细网格 |
| 三维断裂 | 未见长度切口的时空 F1 从 0.69493 到 0.69848，提升不可靠 | [逐键施力和时间](docs/FT21-23-primary.md) · [相同观测对照](docs/FT22R-23R-results.md)。时间修正暂不作为默认方案 |
| 材料覆盖 | 已知结构时扩展材料训练使位置误差降低 71.53%。隐藏结构下再统一反演编号，新四组对照相对原方法降低 71.51% | [FT10C 诊断](docs/FT10C-results.md) · [隐藏内核迁移](docs/FT10C-integration.md)。均为受控合成物理，未标定真实玻璃 |

[运行、恢复与验收复算](docs/FT21-23-runtime.md) · [首轮登记](docs/FT21-23-protocol.md) · [新样本清单](docs/FT21-23-sampling.md) · [逐例指标](results/amd_v04_continuity/metrics/) · [GPU 与计算回执](results/amd_v04_continuity/ledger.json)

~~~sh
python -B -X utf8 tools/physon_amd/v4_analysis23/verify23.py
~~~

初始四项主比较只通过一项。校正模型、相机保护和材料训练均另行登记，使用独立样本，所有早期判定保留。Git 中不存放模型、原始盲测标签或共享训练缓存。下方为此前各轮记录。

## Physon FT18–20 · 未知扰动、状态复用和逐构型支撑

**首轮 7/8，独立复核 6/6。** 三个方向均保留全 Transformer 学习主干。首轮另见部分键时的双达标增幅低于目标，原判定完整保留。复核在全新构型上达到了相同门槛。

|方向|核心结果|能力边界|
|---|---|---|
|FT18 与 FT18R|联合压力下无扰误开率从 96.83% 降到 4.79%。末间隔只剩一次曝光时，复核检出率从 37.13% 提到 62.48%。|第 96 子步后无新证据，仍可能漏报。|
|FT19 与 FT19R|同一内核分叉执行正撞、侧撞、扭转、交变加载、外壳切口后撞击。未见长度的四后续平均位置误差相对先验降低 70.75%。复核在联合留出上又比原反演低 14.70%。|需要已知几何、标定观测和可复位的三向小探测。联合留出缺键 F1 为 0.5714。|
|FT20-P 与 FT20-PR|1,024 个复核构型上，纯位置和另见部分键的错误力与有效支撑双达标率比 FT17R 提高 16.02、14.84 个百分点。|同步参考增加推演时间，未解决所有单例，压力组的位置代价仍超限。|
|FT20-V|在三维结构键上，基础正撞和未见长度切口的误传力积分分别降低 10.97%、17.25%。|主要来自压低初始缺键误判的代价。没有证明新增断裂 F1 提升。|

[验收报告](docs/FT18-20-results.md) · [个例和压力条件](docs/FT18-20-stress.md) · [交互统计页](docs/FT18-20-review.html)（下载后打开） · [复算、成本和推理接口](docs/FT18-20-reproduction.md)

```sh
python -B tools/physon_amd/v4_release20/verify_all20.py
```

Python 与 NumPy 可从 Git 中的逐例指标重算两轮共 1,571 项配对比较。实际云端评分执行 1,110,016 条路径。新训练 56 份权重。模型、训练缓存、原始盲测文件和演示真值另存。以下各轮保持原始结论。

## Physon FT15–17 · 从外表观测到内部结构和局部运动

**首轮通过 5/6 项，独立复核通过 6/6 项。** 观测、时间、物元和键的学习模块继续使用 Transformer。三视角 RGB-D 先估计隐藏内核，随后在撞击过程中按物元更新运动状态。物理求解器继续处理接触、力、积分和不可逆断键。二维单独检验错误传力与有效支撑。

|方向|当前证据|仍未解决|
|---|---|---|
|逐物元形变|完整 FT15 的停测后形变误差比整体更新低 82.04%。未知内核复核中，受扰形变比不更新低 47.84%。|第 44 子步才判定门控，需要已知扰动窗口。压力组无扰时有 95.80% 误开。|
|未知内部结构|从可复位的三向小激励估计 36 个内部材料比例和 227 条候选键。原 FT16 在新同分布家族的缺键 F1 为 0.9126。|增强模型改善压力组，却令同分布材料 MSE 上升 28.34%。默认仍用原模型。|
|传力与支撑|二维复核在只观测位置与另见部分键时，末次错误力分别降低 5.63%、5.32%，末次支撑损失增加 2.83%、2.38%。|仅同分布平均满足限制，单构型和压力组仍可超限。|

[完整验收](docs/FT15-17-results.md) · [压力和逐构型分析](docs/FT15-17-stress.md) · [交互统计页](docs/FT15-17-review.html)（下载到本地打开） · [复算、推演与归档](docs/FT15-17-reproduction.md)

```sh
python -B tools/physon_amd/v4_final17/verify_all17.py
```

仅需 Python 和 NumPy 即可复核两轮 318,464 条评分推演的逐例指标、成对比较、约束和 GPU 回执。训练数据、权重、演示真值与离线运行包另行保管。旧版各轮结论保留在下方。

## Physon FT11–14 · 三视角 RGB-D 驱动三维推演

**三台相机的观测已写回三维物理主干。** 根据当前预测几何读取像素，视角与时间 Transformer 校正两个物体的整体位置和速度。下一子步据此重算接触、结构力、积分和断裂。第 96 子步停测，继续自主推演 64 子步。学习模块保持 Transformer，复核另提供与显式增益或残差概率混合的可选方案。

|方向|验收结果|
|---|---|
|FT13 三维运动|三视角相对无更新和预先指定单视角的末帧位置误差分别降低 89.90%、27.09%。在全新样本上，混合运动校正相对原三视角减小 26.76% 冲量误差，终点断裂 F1 为 0.9646。|
|FT14 内部材料与连接|发射速度有偏时，先验相同的四模板辨认准确率因接入 FT13 从 82.40% 升至 99.99%。压力组为 95.36%。独立复核的运动及后验混合降低 24.33% 末帧位置误差。|
|FT11 停测后更新|残余力和未来断裂 F1 改善，实际存活键的支撑损失仍超限。保留 HR 与 LATCH。|
|FT12 压缩图像|压缩 RGB 和 RGB-D 分别改进 13.70% 和 11.22% 位置误差。只有 RGB-D 满足无损非劣条件。|

两轮共 2,688 个独立合成构型或家族、5,376 个物理情形、379,904 条实际物理推演。验证范围为已标定的带标记模拟物体、既定网格和有限内部假设。真实拍摄、未知几何和任意内部反演尚未验证。

- [主验收与三维数据流](docs/FT11-14-results.md) · [二维结果和 GPU 成本](docs/FT11-12-results.md) · [交互比较页](docs/FT11-14-review.html) · [离线运行与恢复](docs/FT11-14-reproduction.md)
- [三相机像素接口](tools/physon_amd/v4_fusion/rig13.py) · [三维 Observer](tools/physon_amd/v4_fusion/observer13.py) · [物理推进](tools/physon_amd/v4_fusion/volume13.py) · [隐藏结构后验](tools/physon_amd/v4_fusion/belief14.py)
- [首轮判据](results/amd_v04_fusion/tables/gates.csv) · [独立复核](results/amd_v04_refine/tables/gates.csv) · [完整资源账](results/amd_v04_close14/ledger.json) · [跨设备回放](results/amd_v04_close14/portable.json)
- [流式推演入口](tools/physon_amd/v4_fusekit/suite14.py) · [附加控制器](tools/physon_amd/v4_close14/refined14.py) · [校验程序](tools/physon_amd/v4_close14/verify_all14.py)

在仓库根目录执行 `python -B -X utf8 tools/physon_amd/v4_close14/verify_all14.py` 可从 Git 独立重算两轮验收。模型与演示单独保管。下方保留此前各轮历史结果。

## Physon FT8–10 · 连接纠错、视觉观测和三维碰撞

**三个方向已并行完成，两轮共有 1,344 个独立合成构型、114,688 条正式推演。** 学习主干保持全 Transformer。二维视觉和连接策略已在同一推演中运行，三维模型独立接收给定初态与材料描述符。

|方向|验收结果|推荐用法|
|---|---|---|
|FT8 连接与能量|首轮 ENERGY 在位置加连接组未通过。独立复核 LATCH 将末帧动能误差降低 10.27%–10.51%，提前误断减少 24.33%–25.72%|位置优先用原 HR。LATCH 的末帧位置代价为 1.53%–1.61%，晚期错误传力仍有风险|
|FT9 视觉 Observer|无损 RGB-D 比无新增观测的末帧位置误差低 35.52%，比 RGB 视频低 4.33%。逐帧 JPEG 复核未通过|使用已标定的带标记薄片和无损图像。任意真实视频及未知三维几何未验证|
|FT10 体积碰撞|多材料组末帧位置误差 0.001173 格，终点断裂 F1 为 0.9853。细步长参考下为 0.001794 和 0.9706|两物体无摩擦软接触，给定内部材料。没有从图像重建三维体积|

- [三方向验收报告](docs/FT8-10-results.md) · [FT8R 和 FT9R 复核](docs/FT8R-9R-results.md) · [离线交互对照](docs/FT8-10-review.html) · [复现说明](docs/FT8-10-reproduction.md)
- [首轮协议](docs/FT8-10-protocol.md) · [训练设计](docs/FT8-10-design.md) · [计分矩阵](docs/FT8-10-scoring.md) · [复核协议](docs/FT8R-9R-protocol.md)
- [首轮判据](results/amd_v04_wave/tables/gates.csv) · [复核判据](results/amd_v04_revision/tables/gates.csv) · [停测诊断](results/amd_v04_delivery/tables/horizon.csv) · [GPU 及并发记录](results/amd_v04_delivery/ledger.json)
- [能量与连接](tools/physon_amd/v4_wave/state8.py) · [反证策略](tools/physon_amd/v4_revision/revision8.py) · [视频跟踪](tools/physon_amd/v4_wave/tracker9.py) · [三维材料](tools/physon_amd/v4_wave/material10.py) · [三维传力与碰撞](tools/physon_amd/v4_wave/dynamics10.py)

仓库根目录运行 `python -B -X utf8 tools/physon_amd/v4_delivery/verify_all.py` 可离线复核。独立模型、带轨迹的交互页、碰撞短片和原始分片单独保管。下方为此前各阶段的历史结论。

## Physon FT7 · 用新观测更新物元运动和材料估计

**当前缺测研究入口为 FT2 + HR。** 不提供连续损伤读数。从第 32 帧精确的运动和已断连接起算，在第 36、40、44、48 帧接收带噪的部分位置，还可读取局部连接状态。Observer Transformer 校正运动，并用逐键显式历史和同一物体的共享观测更新材料后验。临界伸长率和漏断估计参与风险、有效支撑及断裂提交。此后 16 帧不再获得任何新测量。

|FT7D · 512 个新构型，8 个种子|固定增益 K → HR 末帧位置误差|相对变化|停测后新增断裂 F1|
|---|---|---:|---|
|仅位置|0.017158 → 0.014422|−15.95%|0.1360 → 0.2241|
|位置与局部连接|0.016000 → 0.014067|−12.08%|0.1996 → 0.2450|

六项主要质量比较及成本要求均通过。连续观测改善了轨迹，显式历史对材料辨识有小幅收益。与同样使用共享上下文的 GR 比较，额外逐键历史尚未带来独立的轨迹优势。未来断键召回率、提前误断、动能与压力组外推仍有明显局限。此处的观测是二维模拟传感器数据。已有完整损伤读数时保留此前的 FT2 入口。

- [FT7 最终验收](docs/FT7-results.md) · [逐帧交互结果](docs/FT7-review.html) · [四轮证据与局限](docs/FT7-evidence.md) · [运行、恢复和复核](docs/FT7-reproduction.md)
- [运动与材料 Observer](tools/physon_amd/v4_observer/observer7.py) · [显式历史与共享上下文](tools/physon_amd/v4_ft7c/history7.py) · [物理推演主干](tools/physon_amd/v4_observer/engine7.py) · [独立发布接口](tools/physon_amd/v4_release7/stream7.py)
- [最终统计判据](results/amd_v04_ft7d/tables/gates.csv) · [GPU 总账](results/amd_v04_release7/ledger.json) · [交付文件清单](results/amd_v04_release7/SHA256SUMS)

在根目录运行 `python -B -X utf8 tools/physon_amd/v4_release7/verify_all7.py` 可离线重算 FT7 各轮验收。训练权重和原始实验分片单独保管。下方保留切换前各阶段的结论。

## Physon v0.4 · 全 Transformer 物理推演

**当前研究主干为 FT2。** 物元和键的时间序列、局部连通区域、物元邻域与无向键解码全部使用 Transformer。粗区域表示在生成局部 Q、K、V 前参与计算。预测断键在当前子步末写入连接图，下一子步立即停止传力。保留显式的几何、中心力、阻尼和数值积分。

|观测截止|旧增强版 → FT2 的末帧位置误差|相对变化|末帧断键 F1|改善的训练种子|
|---|---|---:|---|---:|
|第 19 帧|0.020755 → 0.019408|−6.49%|0.3835 → 0.3997|16/16|
|第 32 帧|0.012055 → 0.010966|−9.04%|0.7913 → 0.8072|16/16|

同分布组含 512 个独立模拟构型，终点均为第 64 帧。两个起点通过联合质量要求。晚起点标准实现未通过时间要求，后续独立分块加速通过逐值一致及成本复核。准确预测仍依赖可观察的连续损伤，缺测适配未通过全部要求。当前没有三维与真实影像的验收结论。

- [研究总览与数据流](docs/FT-status.md) · [离线切换 29 组对照](docs/FT-review.html) · [推演包与复验步骤](docs/FT-reproduction.md)
- [FT1 架构](docs/FT1-design.md) · [FT1 训练](docs/FT1-results.md) · [FT2 自主窗口](docs/FT2-results.md) · [FT3 主验收与消融](docs/FT3-results.md)
- [FT4 与 FT4M 加速](docs/FT4-results.md) · [FT5 损伤缺测](docs/FT5-results.md) · [FT6 全参数适配](docs/FT6-results.md) · [资源与回执](results/amd_v04_runtime/ledger.json)
- [模型实现](tools/physon_amd/v4_ft/transformer4.py) · [推演循环](tools/physon_amd/v4_ft/world4.py) · [发布代码](tools/physon_amd/v4_runtime/) · [旧架构快照](docs/FT0-snapshot.md)

在仓库根目录运行 `python -B -X utf8 tools/physon_amd/v4_runtime/verify_all.py` 可离线核对本轮协议、归档和统计。权重与原始数据独立保管。下方为 v0.3 及之前的历史实验，保留当时的研究决定。

## Physon-AMD · 断裂反馈与新种子复验 · 2026-12-26

**P3.2 至 P3.3R 的六轮实验已完成。** 将预测断键从传力图中实际移除，能稳定改善断后中短程位置。16 个全新训练种子中，早期风险精算 256 条和已有可观测损伤时的混合材料判决，分别有 14 组和 13 组降低末帧位置误差。两条路径的额外收益均小于 1%，适用条件不同。末帧速度和双轴加载还需继续研究。

- [研究总览、配置选择和下一轮建议](docs/P3-status.md) · [16 组独立复验](docs/P33R-acceptance.md) · [复现步骤](docs/P33R-reproduction.md) · [六轮资源与文件总账](results/amd_v03_p33r/archive.json)
- [空间注意力验收](docs/P33A-acceptance.md) · [精算预算与未来收益选区](docs/P33B-acceptance.md) · [事前复验协议](docs/PROTOCOL-v0.3-P33R.md) · [末帧主检验](results/amd_v03_p33r/tables/gates.csv)
- 下载后离线打开 [三主干逐帧结果](docs/P32-review.html)、[断键干预与材料对照](docs/P3-evidence.html)、[按训练种子查看复验](docs/P3-replication.html)。

## P3.2X / P3.2Y · 2026-12-26

**漏断是主要缺口。** 在独立开发干预中，给 D 补入漏掉的键及其真实失效时刻，约占真实拓扑可回收末帧位置差距的 78.2%。另一批 256 个新构型上，第 32 帧已有明显损伤时，材料判决使 D 断后 16 帧位置误差降低 2.11%，末帧 F1 从 0.7804 提高到 0.7889。第 19 帧起点未通过联合门槛。

- [误断、漏断和时序归因](docs/P32X-diagnosis.md) · [同观测干预和材料判决验收](docs/P32Y-acceptance.md) · [独立确认裁决](results/amd_v03_p32y/tables/gates.csv)
- [X 清单](results/amd_v03_p32x/SHA256SUMS) · [Y 清单](results/amd_v03_p32y/SHA256SUMS)

## P3.2 · 2026-12-26

**R、D、T 均通过断后运动验收。** 同权重实际断键相对只记录事件，在 256 个新构型上将断后 16 帧的位置误差分别降低 15.76%、15.81%、15.55%。第 64 帧三组区间均跨零，末帧速度误差增加。保留 D，优先定位漏断与误断对长期运动的影响。

- [P3.2 验收与局限](docs/P32-acceptance.md) · [逐帧交互图](docs/P32-review.html)（下载后打开） · [复验与资源记录](docs/P32-reproduction.md)
- [冻结协议](docs/PROTOCOL-v0.3-P32.md) · [机器裁决](results/amd_v03_p32/tables/summary.json) · [配对统计](results/amd_v03_p32/tables/paired.csv) · [归档校验](results/amd_v03_p32/SHA256SUMS)

## P3.0 / P3.1 · 2026-12-26

**P3.0 接口通过，P3.1 完成，保留历史差分 D。** 在 256 个新构型上，16 步位置误差为 D 0.00310675、时间 Transformer 0.00311008。读入历史比相同结构只看当前向量改善 0.77%，尚未达到替换 D 的 5% 门槛。断裂反馈验证见上方 P3.2。

- [P3.1 验收、对照与决策](docs/P31-acceptance.md) · [P3.0 接口和单卡效率](docs/P30-interfaces.md) · [离线交互图表](docs/P31-review.html)（下载后在浏览器打开）
- [执行协议](docs/PROTOCOL-v0.3-P31.md) · [复验命令](docs/P31-reproduction.md) · [机器裁决](results/amd_v03_p31/tables/summary.json) · [完整清单](results/amd_v03_p31/SHA256SUMS)
- [原路线与方案](docs/P3-Transformer路线与首轮方案.md) · [原设计矩阵](docs/P3-first-matrix.json) · [原始三种架构讨论](docs/Transformer驱动物元世界模型的三种架构.md)

原方案中的未启动说明记录了当时的设计阶段。当前状态以验收报告为准。

## Physon-AMD v0.3 · 2026-12-26

**P1 已验收，P2-A 和 P2-B 均达到预设条件。** 主实验在 154 个留出场景上将 16 步位置误差降低了 47.80%。另用 256 对新场景检验低预算断裂预测。未精算区域改用 9,989 参数的逐键模型，在材料波动 ±25% 的新构型上，20% 精算组合 F1 为 0.8075，全精算 F1 为 0.8240，前者断裂推理约快 4.63 倍。实验使用二维仿真状态。

- [P2 验收报告与低预算复核](docs/Physon-AMD-v0.3-P2验收报告.md) · [交互对照图表](docs/P2-review.html)（下载后在浏览器打开） · [复验命令与 GPU 记录](docs/P2-reproduction.md)
- [P1 验收与前瞻勘误](docs/Physon-AMD-v0.3-P1验收报告.md) · [P0 验收](docs/Physon-AMD-v0.3-P0验收报告.md) · [v0.3 统一方案](docs/Physon-AMD-v0.3统一执行方案.md)
- [P2 代码](tools/physon_amd/v3_p2/) · [主实验数据表](results/amd_v03_p2/analysis/) · [配对材料实验](results/amd_v03_p2/extension/analysis/) · [校验清单](results/amd_v03_p2/SHA256SUMS)

## 早期项目

WM04 Wave 1.5 物理世界模型训练实验的代码快照。

## 来源与范围

早期代码来自 GPU 实验快照 `wm04-w15-20261224-a`。

复制内容为 `src/`、`docs/`、`cases/` 及三份结果快照。服务器原目录未修改。模型权重、仿真缓存、逐条轨迹和大规模语料不随仓库分发。

模型是使用 MuJoCo 数据训练的单层 GRU 动力学代理模型，预测车辆/载荷状态和接触、断裂事件，不是视频生成模型。

## 目录

- `src/learn.py`：模型、训练目标、S 臂强度打乱和训练循环。
- `src/dynamics.py`：WorldIR、MuJoCo 场景编译和轨迹生成。
- `src/export.py`：输入特征、监督标签和数据集构建。
- `src/design.py`：数据来源划分与 36 组训练任务。
- `src/exam.py`：模型锁点后的一次性测试与推理。
- `src/metrics.py`：配对 bootstrap、保护项和继续/停止判决。
- `docs/PROTOCOL.md`：冻结的实验协议。
- `cases/`：设计清单及冻结配置。
- `out/`：训练代码哈希冻结清单及其引用的生产元数据。
- `results/`：测试面板信息和最终 `STOP` 判决结果。

## 运行说明

这是绑定原实验目录结构、哈希锁点和 GPU 租赁流程的研究快照，不是已做成独立 Python 包的安装版。直接复跑需要 MuJoCo、NumPy、PyTorch 以及原实验目录和语料环境，并设置 `W`、`S`、`BASE` 等原流程环境变量。不要通过修改源码绕过哈希检查；新实验应另建运行目录并重新冻结协议、设计、代码和训练配置。

## Physon 后续研究

- `docs/Physon图元世界模型-核心概念与世界本体.md`：Physon、PhysLink、PhysField 与世界本体。
- `docs/Physon总纲-以观察者为核心的物元世界模型.md`：结合连续时间、语义起源和追踪意图三篇论文的 Observer 总纲。
- `docs/Unreal与Kimi数据生产及验证训练.md`：Unreal 环境核查、Kimi K3.2 Flash 数据生产和验证训练方案。
- `tools/physon_data/`：可运行的数据生成、Kimi 观察标注和试点训练代码。
- `docs/Blender物理与渲染数据管线.md`：Blender Bullet 与 Cycles 无头物理产图及验证训练结果。
- `docs/绳索布料液体物理数据试验.md`：刚体链绳索、Cloth 布料与 Mantaflow 液体/粘度对照试验。
- `docs/Physon物元标准设计-四单元与程序化构图.md`：四几何体元、程序化构图与观察者尺度设计。
- `docs/Physon-AMD-v0.1原型训练报告.md`：物理风险注意力、粗细分工、断裂模型与事件 Transformer 的真实训练及负结果分析。
- `docs/Physon-AMD-v0.2原型训练报告.md`：Edge-QKV 残差精细模型、收益注意力与 scheduled sampling 的对比实验。
- `docs/Physon-AMD进度报告-v0.2复核与改进路线.md`：v0.2 结论复核、实测的测试集材料场泄漏与 P0–P3 改进路线。
- `tools/physon_amd/audit_leakage.py`：材料场泄漏只读审计脚本，复现复核报告 3.2 节的统计。
