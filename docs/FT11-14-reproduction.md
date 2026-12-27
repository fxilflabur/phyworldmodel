# FT11–14 离线使用、复核与恢复

2026-12-27 UTC · [三维与总验收](FT11-14-results.md) · [二维与计算成本](FT11-12-results.md) · [交互对照](FT11-14-review.html)

## 1. 入口

|用途|内容|
|---|---|
|浏览正式实验|下载仓库的 `docs/FT11-14-review.html`，用浏览器打开。切换方向、面板、输入、场景与比较指标。|
|检查实际演示|独立归档中的 `FT11-14-lab.html` 内嵌 41 条演示、6 条数值参考和相机输入。点缩略图看 RGB 和深度，拖动旋转，按帧切换。|
|直接观看|归档根目录的 `FT13-14-observer.mp4`。前 14 秒展示无观测和三视角更新的差异，后 14 秒展示四假设概率。|
|离线推演|模型包 `physon-ft11-14-complete.zip` 解压到 `physon-fusion/`，默认 CPU。|
|核对完整实验|Git 仓库或离线 ZIP 中的 `source/`，包含两轮构型级配对计分和全部结果选择规则。|
|恢复 Git 历史|随离线 ZIP 附加的完整 bundle，保留 v0.4 研究分支、旧 v0.3 分支和四个封存标签。|

个人仓为 [fxilflabur/phyworldmodel](https://github.com/fxilflabur/phyworldmodel)，分支 `v0.4/physon-transformer`，本轮标签 `archive/physon-ft11-14-multiview-20261227`。起点为 `fc04ca01430a96a2dfe5a4662d58c81de7bf9f88`。未改动默认分支或 Gitee 上游。独立归档位于 `D:/explorations/archives/physon-ft11-14-20261227/`。

|独立文件|字节|SHA-256|
|---|---:|---|
|`physon-ft11-14-complete.zip`|19,784,647|`6a5aec1b9504144115bd1785ebf7a00fd29a0224ebc361dde586f32b6448c1cd`|
|`physon-ft11-14-replays.zip`|20,702,212|`11ac7d49ab79502d08826193749e5703bc8db097a552837e3ffbb161317b0a38`|

第一份是可推演包，430 个文件含 120 份权重。原 FT8–10 套件在 `prior/`，本轮 40 份新权重在 `weights/`。第二份是独立演示输出与数值参考，解压为 `replays/`。**预测入口不依赖第二份包。** 示例均由非测试构型生成，不包含正式测试轨迹。只需查看交互页和影片时不需要 Python。

## 2. 第一次推演

解压预测包进入 `physon-fusion/`。需要 Python 3.10+、NumPy、PyTorch、Pillow。指定未占用的输出名。下面按常用路径列出可复现命令。种子可选 101–108，默认 101。不要用 Python 优化开关关闭物理断言。

```sh
python -B suite14.py --check
python -B refined14.py --check

python -B suite14.py --stage ft13 --mode open --output open.npz
python -B suite14.py --stage ft13 --mode single --output one_camera.npz
python -B suite14.py --stage ft13 --mode multi --output three_cameras.npz
python -B refined14.py --stage ft13 --mode contact --output combined_motion.npz
python -B refined14.py --stage ft13 --mode drop_contact --output two_at_a_time.npz

python -B suite14.py --stage ft14 --mode multi --output inferred.npz
python -B suite14.py --stage ft14 --mode known --input samples/ft14_known.npz --output known_motion.npz
python -B refined14.py --stage ft14 --mode contact_blend --output robust_inference.npz
python -B refined14.py --stage ft14 --mode blend --images samples/alt0 --output same_shell.npz

python -B suite14.py --stage ft11 --mode LATCH --output latch.npz
python -B suite14.py --stage ft11 --mode dense --output experimental.npz
python -B refined14.py --stage ft11 --mode force --output load_aware.npz
python -B suite14.py --stage ft12 --mode VD --method gate --output rgbd.npz
python -B refined14.py --stage ft12 --mode velocity --output rgb_only.npz
```

首轮默认保留原学习路径和原 LATCH。可选的 `refined14.py` 在同一冻结模型上应用复核设置。请结合联合判据判断是否适用。FT11 的 dense、selective、force 都是研究对照。FT12 默认用标定薄片的质量 65 逐帧 JPEG 解码像素，若用无损对照，可加 `--images prior/sample`。不要把四路对比图或演示 MP4 当成测量帧。

## 3. 接入已有数据或逐帧程序

FT13 输入 `samples/ft13.npz` 必须包含 x、v（B×186×3）、mass（B×186）、category（B×186，0 或 1）、materials（B×2×2）、absent（B×1504，布尔型）。FT14 用公开的 shell 代替 category 和 absent，36 个内核位置填 −1，其他保持 0 或 1，本模板质量固定 1.18。没有真实内核标签、真实完整连接图和扰动幅值字段。所有节点按 [FT10 网格顺序](../tools/physon_amd/v4_wave/bodies10.py)。直接推演 1 至 64 例，四假设联合每批 1 至 16 个输入。

三维命令行的 `--images` 指向包含 `cam0`、`cam1`、`cam2` 的目录。每路文件为 `rgb_008.png`、`depth_008.png` 等，时点依次为 008、020、032、044、056、068、080、096。RGB 使用 192×192×3 的 uint8，深度用 16 位无符号整数，零为缺失。投影和深度刻度见 [rig13.py](../tools/physon_amd/v4_fusion/rig13.py)。需匹配已知视角、分辨率、几何和标记条件。文件接口每次读一个构型。程序接口支持批量。

```python
from suite14 import Fusion, DATES, pixels, load_npz
from refined14 import Controlled

model = Fusion(seed=101)
initial = load_npz("samples/ft13.npz")
track = model.stream(initial, mode="multi")

for step in DATES:
    rgb, depth = pixels("samples/ft13", step)
    report = track.frame(step, rgb, depth)
    print(step, report["x"].shape)

solution = track.finish()
print(solution["x"].shape, solution["hit"], solution["violations"])

prior = load_npz("samples/ft14.npz")
hidden = Controlled(101).stream(prior, "contact_blend", hidden=True)
for step in DATES:
    now = hidden.frame(step, *pixels("samples/ft14", step))
    print(step, now["probabilities"])
branches = hidden.finish()
```

- frame 仅接受下一个时点。每次输入批量 RGB 形状为 B×3×192×192×3，深度为 B×3×192×192。将不可用相机对应的两组像素一起置零，可模拟整路掉线。finish 会停止读图，自主推进到 160。至少一包后可提前结束隐藏推断。重复帧、倒退、额外隐藏输入和已结束流会被拒绝。
- x、v 均含起点和 40 个记录帧。每一帧对应 4 个步长为 0.01 的子步。三维 first、hit 采用子步编号，161 表示未断或未接触，0 表示预存缺键。contact 三列为记录时刻重叠点对数、法向力标量和、最大重叠。jumps 五列为位置、速度修正均值、线动量和角动量变化范数、动能变化。correction 和 work 分别记录外部测量动能与物理力功。
- FT14 的 probabilities 按材料 0 完整、材料 0 缺键、材料 1 完整、材料 1 缺键排序。**online_x 是当时根据既有观测选出的状态。** finish 返回的 x、v、first 是最终分支的完整一致历史，回看时不能将其作为早期在线判断。branch_x、branch_first 用于查明每个候选的完整运动及断裂。切换最可能的候选可能让显示状态跳变，分支内部不恢复永久断键。
- FT11 使用 `prior/sample/observed.npz`，FT12 使用 `prior/sample/start.npz` 与 `samples/jpeg65/`。二维时间编号按帧，帧 32–64 含 33 个位置，断键时刻按 0.03 子步，257 为未断。旧例及其参数见 [FT8–10 复现说明](FT8-10-reproduction.md)。

## 4. 两轮验收重算

从个人仓或解压后的 `source/` 目录执行。基础校验只需 Python 和 NumPy。四项清单分别检查 [首轮实验](../results/amd_v04_fusion/SHA256SUMS)、[原发布](../results/amd_v04_fusekit/SHA256SUMS)、[独立复核](../results/amd_v04_refine/SHA256SUMS)、[最终发布](../results/amd_v04_close14/SHA256SUMS)。

```sh
python -B -X utf8 tools/physon_amd/v4_close14/verify_all14.py
python -B -X utf8 tools/physon_amd/v4_close14/verify_all14.py --tests
python -B -X utf8 tools/physon_amd/v4_close14/verify_all14.py --tests --archive ARCHIVE
```

用实际离线包的解压根目录替换 `ARCHIVE`。直接在完整离线 ZIP 的 `source/` 运行时，可用 `..` 或 `../`。带 `--tests` 的八个合成微型测试需 PyTorch 和 SciPy。带 `--archive` 时需要 Pillow，根目录须同时有两个最终 ZIP、其展开树以及带演示的 HTML。单独取得两份最终 ZIP 时，先用 `python -B tools/physon_amd/v4_fusekit/build14.py --archive ARCHIVE` 构建交互页。

1. [首轮校验器](../tools/physon_amd/v4_fusion/verify_fusion.py) 重算训练选择、开发故障、校准、设备租用、45 条路径、362 组比较与主区间。独立计算交叉重采样时，先按场景聚合再应用种子权重。
2. [复核校验器](../tools/physon_amd/v4_refine/verify_recheck.py) 独立检查新材料与相机来源、62 项选择回执、19 条复核路径、118 组比较、主区间和对照门槛。两个面板的输入分片摘要不重合。重算通过包含未过关的原始结论。
3. [总校验器](../tools/physon_amd/v4_close14/verify_all14.py) 核对原模型和四份追加文件摘要、GPU 总账及 25 项隔离核对。封装验证先在研究程序上生成开发集输出摘要，另在临时目录以 `python -I -B` 加载新解压的 ZIP。在相同 GPU 环境按字段核对，首轮 18 条路径的 242 个数值字段，复核 7 条路径的 104 个字段，全部一致。二维和 FT13 各用 64 个开发输入，FT14 用 16 个不同家族的独立观测历史。
4. [页面校验](../tools/physon_amd/v4_fusekit/verify_lab14.cjs) 需要 Node.js、playwright-core 和通过 `CHROME_BIN` 指定的 Chrome。执行 `node tools/physon_amd/v4_fusekit/verify_lab14.cjs ARCHIVE`，离线检查首轮及复核、五种屏宽、在线分支、图像时钟、交互和计分表。短片的 [渲染入口](../tools/physon_amd/v4_fusekit/render14.cjs) 使用相同环境和 FFmpeg，在无同名影片的新目录执行。

## 5. 跨设备和演示边界

[Windows CPU 核查](../results/amd_v04_close14/portable.json) 在本地对照云端的 41 个演示，终点连接集合与 FT14 的最终假设完全相同。5 条演示共 11 个首断时刻不一致，其中 10 个偏移一子步，FT12 的旧压缩 RGB-D 对照中，边 6858 在 GPU 的第 192 子步和 CPU 的第 202 子步切断，跨越停测边界。它会影响按事件时窗计分。不能把 GPU 正式结论理解为任意 CPU 都能逐值复现。

对全部 16 组 FT14 演示再查 8 个时点，128 次最可能假设选择全部一致，单个概率最大差约 0.1253。41 组终点平均位置差的最大值为 9.46×10⁻⁵ 格。完整记录见 [首断与逐包差异](../results/amd_v04_close14/timing.json)。可分别用 `portable14.py ARCHIVE` 和 `timing14.py ARCHIVE` 重做本机诊断，两脚本在 `tools/physon_amd/v4_close14/`。正式结果只取锁定的云端评估。

演示使用种子 101。二维复用 FT7 非测试薄片。FT13 从 16 个非测试展示构型中按非零真实断键数选中位，索引 11。FT14 预先取展示家族 0 的四个内部组合。交互页的几何量化为三维 1/3900 格、二维位移 1/8192 格，数字误差来自量化前轨迹。影片以 24 fps 输出 672 帧，几何按记录帧插值，状态估计在包到达后更新，断裂按子步标记。演示不能代替总体统计。

## 6. 云端路径与独立重训

以下只是封存位置。不要把新结果写入已锁目录。独立重新拟合需从专用工作目录恢复历史模型、P0 数值参考、P2 租用启动器、FT2–FT10 依赖及各级版本。先按工作区云端要求核对卡上进程、预约、锁和显存。训练、推理都不需要 LLM 或 VLM。

- 计算目录在 `/opt/explorations/runs/`，分别为 `physon-v04-fusion-20261227`、`physon-v04-fusekit-20261227`、`physon-v04-refine-20261227`、`physon-v04-close14-20261227`。使用 `/opt/explorations/venv`。正式云端回执中的 PyTorch 为 2.14.1+cu130。
- 原始模型与分片在 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v04_fusion_20261227`、`amd_v04_refine_20261227`。两轮在导出时逐项核对 [213 份](../results/amd_v04_fusion/tables/inventory.json) 和 [129 份](../results/amd_v04_refine/tables/inventory.json)，共 17,906,452,030 字节。独立 ZIP 位于 `/mnt/sfs_turbo/explorations/archives/physon-v04-fusion-20261227`。
- [首轮锁](../results/amd_v04_fusion/lock.json) 和 [复核锁](../results/amd_v04_refine/lock.json) 的 programs 记录确认前的准确源码与协议，启动器为 [launch.py](../tools/physon_amd/v3_p2/launch.py)。W、S 指向新建的计算与持久化目录。WX、SXW 对应旧 wave。REV、SRV、DL 对应 FT8R、FT9R 和旧发布。FUS、SFU 对应本次首轮计算目录和持久化目录。BR、SB 指向复核。PACK 指向原发布。各阶段的 src 放在其依赖之前。
- 首轮按 base、devcache 及其修正、cache、pilot、fit、tune、guard、sparse、practice 顺序进行，先锁定再 new、panel、score。复核按 warm、choose、practice 选择及开发核查，再建新锁、新面板和新队列。作业三元组保存在各阶段 queue.json 中，实际历史源码对应 [首轮版本表](../results/amd_v04_fusion/account/versions.json) 和 [复核版本表](../results/amd_v04_refine/account/versions.json)。初始设备检查代码见 aaeaee8，首版验包程序见 53c0ce3。
- [Git 对照提交](https://github.com/fxilflabur/phyworldmodel/commit/50d8c30ffba5e1a0948397bea4248d64605207fc) 早于第一次正式制数，独立复核也在 [7d3bb1c](https://github.com/fxilflabur/phyworldmodel/commit/7d3bb1c2aad187dc23a71c03e679ba870065100d) 封存规则后才制数。两轮未通过项均保留。
- 只用 Git 可逐案例重算验收和成本，结合离线包可运行预测和回放。原始大规模输入、正式轨迹、缓存和云端调度环境另存，未混入个人 Git 仓和离线 ZIP。无源数据时校验的是清单、统计与回执，无法重新读取远端原始轨迹。
