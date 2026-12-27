Physon v0.4 · FT7 Observer 流式物理推演

独立运行
需要 Python 3.10 及以上、NumPy 和 PyTorch。解压后在 stream7.py 所在目录运行。
python -B stream7.py --check
python -B stream7.py --output out.npz
python -B stream7.py --positions-only --mode HR --output xy_only.npz
python -B stream7.py --mode OPEN --output open.npz
python -B stream7.py --mode K --output fixed_gain.npz

默认使用 CPU、FT2、101 号种子和清单指定的研究配置。默认文件 sample.npz 是一份额外生成的合成前缀与四包局部观测。它没有未来真值、连续损伤、真实速度和材料属性。--positions-only 丢弃额外的连接观测，已知的初始连接保持不变。已有文件不会被覆盖。

通用 CUDA 可选 --device cuda。仅批量 64 的兼容环境可加 --fast。该模式要求 Linux、NVIDIA GeForce RTX 5090、PyTorch 2.14.1+cu130、CUDA 13.0、Triton 3.8.0。首次请求需编译内核，切勿在未持有项目设备锁时运行共享 GPU。切换设备或批量形状可能改变临界断裂的走向。不要关闭 Python 断言。

Python 流式接口
from stream7 import Predictor, read_stream
prefix, packets = read_stream("sample.npz")
model = Predictor(parent="FT2", seed=101, mode="HR").start(prefix)
for packet in packets:
    model.advance(packet["frame"])
    before = model.result()
    model.observe(**packet)
    after = model.result()
    print(packet["frame"], after["count"].max(), after["posterior"][0,0])
forecast = model.advance(64).result()

每次可跳过一包，或只提供位置、可见掩码和帧号。新数据必须在该帧末、下一子步开始前提交。同一时刻只能接收一次。不观测时刻不得把预测伪装成测量。所有主比较的默认时点为 36、40、44、48 帧，最后 16 帧完全自主。使用 OPEN 时不调用 observe，LAST 和 LAST-HR 只在第 48 帧调用。predict(prefix,packets) 已实现这些路径的选择。

输入格式
同一批量 B 为 1 至 64 个独立构型。每帧 4 个 0.03 子步，坐标以格距为单位，参考网格已中心化。所有编号须与 mesh.npz 的 x0、src、dst、rest 相同。
x          [B,33,1600,2]   从第 0 帧到第 32 帧末的精确位置。
first      [B,15130]       已知首断原生子步号 0..128，0 为原始缺口，其余未断为 257。
rate,ramp  各 [B]          给定的最终加载幅度与正的上升时间。
A          [B,2,2]         作用在参考坐标上的已知外部加载方向矩阵。
times      [T]             严格递增，取自 36、40、44、48。
xy         [B,T,1600,2]    实测坐标，未测位置会由掩码清除。
seen       [B,T,1600]      布尔型，可见物元。
known      [B,T,15130]     布尔型，本包实际观测到连接状态，两端须可见。
broken     [B,T,15130]     布尔型，known 中已断的子集。无此测量时两组掩码都填 False。

模式
K 为固定增益，N 为只校正运动，M 为递归材料记忆，I 为瞬时材料，LAST 为只在最后更新 M。
R 和 IR 分别关闭 M 或 I 的刚度均值混合。C 和 Q 单独保留临界伸长率或漏断通路。Z 将 R 的材料注意力历史换成先验。
FT2 还提供 L、T、G、H 四种测量历史与全物体观测汇总的组合。H 同时使用两者，GR 和 HR 对应关闭刚度均值混合的 G、H，LAST-HR 只在最后接收 HR 观测。
不同主干不共用原网络权重。可选 FT6 是无损伤适配研究对照。完整观测的旧 FT2 仍用先前的独立包。

输出
x、v 为第 32 帧末到当前帧末的状态。有观测的帧取校正之后的状态，pre_x 和 pre_v 另存更新前状态。first 是预测或在收到报告时提交的首断子步，未知为 257。cause 的 0、1、2、3 分别为无新增提交、自主物理推进、传感器直接确认、材料模型推断漏断。live 是当前承力图。risk 是累计危险率，不是概率。
posterior 的最后一维依次为刚度均值、临界伸长率均值、刚度标准差、临界伸长率标准差、最近的漏断概率。最后一项不等于未来断裂概率。count 是对此键写入材料证据的次数。未更新或失效键可能保留先前值，需结合 live、count 使用。materials 和 observations 是各次更新后的记录。residual 为归一化的净内力、力矩、动量平衡残差，violations 为 9 项物理与观测写入检查。
局限为二维、已知网格、动作与起点连接。不能直接输入任意照片、视频、三维物体或未知网格。材料估计是仿真模型的估计，不能据此判断现实物体的安全性。
