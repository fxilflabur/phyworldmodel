# FT25 / FT25M · 复算与离线接续

## 公开研究树

在根目录运行以下命令。仅需 Python 3.10 以上和 NumPy。实测 Python 3.11.4、NumPy 2.4.6。

~~~powershell
python -B -X utf8 tools/physon_amd/v4_resolution25/verify25.py
~~~

程序从[逐试件计分](../results/amd_v04_resolution25/scores/)和[多材料计分](../results/amd_v04_resolution25/multi/)检查标识顺序、双生家族配对、首断计数一致性和约束上限，重新计算均值、比值、微平均 F1 和 50,000 次双维区间，再比对训练曲线、接续回执及计算统计。计分 CSV 每行由 seed、family、twin 唯一定位，余列为分支字母及指标。重采样保持同一家族内双生试件配对。物理积分内部的断后零力检查由原运行记录提供，公开计分没有逐键标签或权重。

## 私有运行包

解压 `FT25-offline.zip`，进入 `FT25` 目录，使用尚不存在的输出文件名。仅需 PyTorch 和 NumPy，默认 CPU。旧版二材料入口和新增的多材料入口共用已核验的前向基础。额外保留全部配对学习权重。模型包不包含评分参考、训练缓存或真实隐标签。

~~~powershell
python -B -X utf8 check_release.py
python -B -X utf8 state25.py --input examples/base.npz --output base-loaded.npz
python -B -X utf8 state25.py --input examples/long.npz --free --output long-free.npz
python -B -X utf8 portable_m.py --state examples/multi/trio_state.npz --history examples/multi/trio_history.npz --output trio-loaded.npz
python -B -X utf8 portable_m.py --state examples/multi/long_state.npz --history examples/multi/long_history.npz --free --output long-free-m.npz
~~~

D 的输入是二材料的第 80 步预测记录和稀疏运动历史。多材料示例是已经由 FT24 set 得到的检查点和单独的九帧历史，包含 trio、quad、long，可加 `--baseline` 改用守恒插值。示例从已推断状态继续，不重复相机反演。每 4 步输出一帧，首帧 84，末帧 160。first 为 0 时初始缺键，1–160 为首断步，161 表示仍存活。

本地解包逐文件核对 746 项。CPU 复演包含 D 的 8 个检查试件与两尺寸各 16 个展示试件，另有 M 三组各 4 个。与云端 GPU 对照，有载首断时间逐项相等。有载最大坐标绝对差 D 约 1.96×10⁻⁵、M 约 2.22×10⁻⁵，M 无载约 3.11×10⁻⁵。相同设备重开 FT25M 状态与历史时，有载和无载 24 项输出逐值一致。跨设备比较和同一设备重编号检验使用不同条件。见[复演结果](../results/amd_v04_resolution25/replay.json)。

## 展示与证据

- `FT25-lab.html` 离线比较独立参考及九个分支。展示集每种尺寸 16 个试件，在预测和参考都有旧伤的试件中，按 D 相对 C 有载位置收益取排序中间、最小和最大个例。可选无载、切面、旋转与向量对照。箭头放大八倍，实际物元保持原始位置。
- `FT25M-bridge.html` 用同一 CPU 上的实测轨迹比较 B、M 和材料行反序后重新运行的 M。十二个展示试件均可切换，界面展示模型之间的距离。两份 HTML 都在断开网络的桌面与窄屏浏览器上检查过。
- `FT25-private-evidence.zip` 收录源码快照、运行队列、分阶段耗时、设备采样、训练缓存摘要、标量计分及非盲样例。权重在离线包单独保存，受限数据没有写入 Git。原始拟合缓存保留在独立实验目录。按包内 `SHA256SUMS` 核对文件。
- [阶段代码](../tools/physon_amd/v4_resolution25/)中，stage25.py 提取所需的 FT22 和父版本函数，check25.py 跑基准，gather25.py 和 fit25.py 生成开发数据并拟合，calibrate25.py 检查静止和存档，study25.py 核验封存后执行主面板。diagnostics/ 和 multi/ 在独立版本中运行，report/ 负责计分导出、部署包、CPU 复演和展示。实际运行涉及既有模型、设备锁和私有路径，在离线复算时无需连接云端。
