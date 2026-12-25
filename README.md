# phyworldmodel

WM04 Wave 1.5 物理世界模型训练实验的代码快照。

## 来源与范围

代码原封复制自 GPU 服务器 `121.36.230.20`：

`/opt/explorations/runs/wm04-w15-20261224-a`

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
