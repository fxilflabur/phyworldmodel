# FT8–10 运行、重算与恢复

2026-12-27 · [主验收](FT8-10-results.md) · [独立复核](FT8R-9R-results.md) · [交互对照页](FT8-10-review.html)

## 1. 选择入口

|需要做的事|所需文件|环境|
|---|---|---|
|比较正式结果、换组、换指标、查看时间曲线|仓库中的 `docs/FT8-10-review.html` 下载后在浏览器打开|现代浏览器，完全离线|
|播放独立样例、旋转观察碰撞、查看断键、RGB 和深度|独立归档根目录中的 `FT8-10-lab.html`|现代浏览器，数据内嵌|
|直接观看四路同步碰撞|独立归档的 `FT10-impact.mp4`|H.264，15 秒，无声|
|重算正式分数、95% 和 97.5% 区间、门槛与资源账目|本仓快照，含逐构型 CSV 与回执|Python 3.10+ 和 NumPy|
|运行独立模型|最终包 `physon-ft8-10-final.zip` 解压出的 `physon-lab/`|NumPy、PyTorch、Pillow。读取 MKV 另需 OpenCV 或 FFmpeg 和 ffprobe|
|重新拟合或逐原始轨迹验算|原云端依赖、数据、锁、预备网络及独立工作目录|原研究环境，按项目锁管理 GPU|

个人仓库使用 `v0.4/physon-transformer` 分支和带注释标签 `archive/physon-ft8-10-parallel-20261227`。原 FT7 标签为 `archive/physon-ft7-observer-20261227`，提交 `b1c9bdb70b4f6edee4af08bde7754b693bf8f086`。旧版保留 `v0.3/physon-amd` 及切换前标签。没有改动默认分支或原作者上游。

## 2. 仅用 Git 重算

在仓库根目录执行。保持 Python 断言开启，不使用 `-O`。建议 NumPy 使用单个 BLAS 线程。

```sh
python -B -X utf8 tools/physon_amd/v4_delivery/verify_all.py
python -B -X utf8 tools/physon_amd/v4_delivery/verify_all.py --tests
```

第二条另需 PyTorch 和 SciPy，含四项 CPU 合成回归。检查异常观测时间、撤销疑似状态与永久失效的边界，检查光学单通道隔离、空白观测、重复帧、未来标签污染及学习路径梯度，复核三维双精度参考、旋转和分离控制。

校验器依次交叉核对四份清单、训练和参数选择、数据与代码锁、任务覆盖、状态违规、按案例配对的主结果、独立区间、步长细化、相机分母、云端文件回执、发布文件标识、GPU 时间和跨阶段租用。最后按相同 CSV 重建交互页，比较内容。检查通过表示归档可信且决定可复算，包含原始的失败结论。

- [首轮重算](../tools/physon_amd/v4_wave/verify_wave.py) 预期 FT8 首轮整体未过，FT9、FT10 通过。
- [独立复核](../tools/physon_amd/v4_revision/verify_revision.py) 预期能量与纠错通过，有损图像复核未过。
- [停测后诊断](../tools/physon_amd/v4_delivery/diagnostics.py) 独立核对 128 项诊断。它不改动判据。
- [统一校验](../tools/physon_amd/v4_delivery/verify_all.py) 核对 51 次租用、216 个云端文件回执、17 组路径和 151 个检查字段。当未提供独立包时，仅检查登记的标识和证据，无法在本地重散列云端原始文件。

各阶段不可变清单为 [wave](../results/amd_v04_wave/SHA256SUMS)、[wavekit](../results/amd_v04_wavekit/SHA256SUMS)、[revision](../results/amd_v04_revision/SHA256SUMS) 和 [delivery](../results/amd_v04_delivery/SHA256SUMS)。

## 3. 含模型的离线包

本机归档根目录为 `D:/explorations/archives/physon-ft8-10-20261227/`。最终离线 ZIP 也可解压到另一处，内含仓库源码快照 `source/`、Git bundle、下面两个 ZIP 和已解压的模型与示例、查看页及短片。用根目录 README 中的命令即可离线复核。

|文件|SHA-256|内容|
|---|---|---|
|`physon-ft8-10-final.zip`|`4905e9e6ece97238a1bb882129b290dbf1585613dfbc3a3c25b610a0d8415fc3`|123 个文件。保留原有 40 份权重，新增 40 份，含 5 帧 FFV1 和逐帧 RGB、16 位深度|
|`physon-ft8-10-examples.zip`|`8b15d909549e2d1a50329c080a02000471d4912ecf026a9bfb29259174d6a664`|18 个模型输出和两份独立参考。参考只用于展示和计分|

单独使用上面两个 ZIP 时将它们解压到同一目录，保留两个原始 ZIP。在 Git 仓库根目录执行以下命令，用实际文件夹替换 `ARCHIVE`。若已从完整离线包运行，可从包根目录给脚本路径加 `source/` 前缀，用 `.` 代表 `ARCHIVE`。

```sh
python -B -X utf8 tools/physon_amd/v4_delivery/build_lab.py --archive ARCHIVE
python -B -X utf8 tools/physon_amd/v4_delivery/verify_all.py --archive ARCHIVE --tests
python -B -X utf8 tools/physon_amd/v4_delivery/portable.py ARCHIVE
```

已附查看页时可以跳过第一条。它会依据已封存的 CSV 及独立示例重建网页，其余命令只校验。归档校验需 Pillow。最后一条以临时目录从命令行回放实际样例，报告 CPU 和示例 GPU 之间的数值差异，可用 `--record my-run.json` 另存新记录。

## 4. 运行推演

下列命令在 `physon-lab/` 目录执行。明确选择策略和未使用的输出文件名。示例读取本地样本，默认使用 CPU 和种子 101。可用 `--seed` 选择 101 至 108。CUDA 正式评估遵循项目设备租用规则。已有云端批量优化只为规定的软件栈和 64 个不同构型启用。

```sh
python -B suite.py --check
python -B revised.py --check
python -B suite.py --stage ft8 --policy HR --output hr.npz
python -B revised.py --stage ft8 --policy LATCH --output latch.npz
python -B suite.py --stage ft9 --mode VD --video sample/camera.mkv --output rgbd.npz
python -B revised.py --stage ft9 --policy LATCH --video sample/camera.mkv --output combined.npz
python -B suite.py --stage ft10 --body multi --output volume.npz
```

- **FT8** 用 `sample/observed.npz`。原 `suite.py --stage ft8` 省略策略会选择首轮研究对照 ENERGY。请显式选择 HR，或使用 `revised.py` 的 LATCH。另可切换 OPEN、HOLD、REVISE、ENERGY、SHARP。输入格式详见包内 `frozen/README.txt`。只输入当帧可见位置和已报告的连接状态。输出首断时刻 `first` 以 0.03 子步编号，未断哨兵为 257。`cause` 中 1 表示模型物理判据，2 表示传感器直接确认，3 表示原始补断。未确认的怀疑和解除历史见 `confidence_history`、`tentative_history` 和 `released`，功和能量用 `work_labels` 查 `work`。
- **FT9** 使用 `sample/start.npz` 以及第 32、36、40、44、48 帧的 512×512 标定 RGB 和深度，或用同一顺序的 5 帧无损视频替代 RGB。无损示例视频解码后与 5 张 PNG 逐像素一致。首帧提供标定，单帧 S 不使用历史偏移。二维投影为 (255.5 + 11 x, 255.5 + 10.56 y)，深度背景 52 + 0.28 y，按 1024 缩放。仅 `--mode V` 或 `S` 不需要深度，`D` 不用 RGB。`VD` 使用两者，`A` 是双通道显式质心。请勿将演示用的四路对比 MP4 当成传感器输入。
- **FT10** 使用 `sample/volume.npz`。物元顺序固定，三维初态 `x` 和 `v` 为 B×186×3，`mass` 和 `category` 为 B×186，`materials` 为 B×2×2。批量为 1 至 64。输出 41 帧轨迹，`first` 和 `hit` 使用 0.01 子步编号，未发生为 161。`axis_a` 和 `axis_b` 给出边端点，`contact` 为记录时刻的重叠对数、法向力标量和、最大重叠。可将 `multi` 换为 `homogeneous`、`ghost` 或 `uncut`。

程序接口也可按时点接收图像。以下示范从本地样例按顺序传入已经到达的图像。每次 `frame` 都先推进到观测时刻，再构造测量并写回。生产者可替换为实时数据源。

```python
from suite import load_camera, load_npz, TIMES
from revised import RevisedSuite

model = RevisedSuite(seed=101)
model.start(load_npz("sample/start.npz"), "LATCH")
rgb, depth = load_camera("sample", "VD", "sample/camera.mkv")
for j, frame in enumerate(TIMES):
    packet = model.frame(frame, rgb[:, j], depth[:, j], "VD")
result = model.finish()
print(result["x"].shape, result["violations"])
```

## 5. 逐字段验包与跨设备差异

云端先在原研究代码生成开发组结果摘要，另用 `python -I -B` 从独立临时目录解压预测包，在相同平台、同一批 64 个开发构型上对照。第一轮检查 14 条路径，追加 SHARP、LATCH、VDR 三条，合计 151 个选定输出字段完全一致。原始开发标签不进入独立包。具体检查见 [首轮验包](../results/amd_v04_wavekit/qa/) 和 [追加验包](../results/amd_v04_delivery/qa/)。

[Windows CPU 回放](../results/amd_v04_delivery/portable.json) 使用另存的非测试演示样本，对照包内 GPU 轨迹。LATCH、VD、多材料的首断时刻全部一致。VDR 有一条边不同，零起始编号 11133 在 GPU 第 203 子步、CPU 第 204 子步由物理判据切断。两者均在第 51 帧内。1、2、4 个 CPU 线程下都复现此时差。2 线程下跨端 VDR 位置分量最大差 3.72×10⁻⁵，末帧平均位置差 7.98×10⁻⁷ 格。四条路径终点断键集合相同且没有物理违规。这个例子说明离散事件对小数值差敏感，不承诺跨处理器、库版本和执行批量逐子步相同。

演示样本与正式 1,344 个构型分离。二维复用 FT7 的 4507301 号展示样本。三维在八个展示构型中按非零真实断键数取中位，选中索引 4。图表使用量化前轨迹，网页为减小体积用 1/8192 格的二维位移和 1/4000 格的三维坐标。短片只在三维记录帧间插值位置，断裂按原子步生效，力和位置误差取最近完成的记录帧。

可选浏览器复核需要可被 Node.js 解析的 `playwright-core`，用 `CHROME_BIN` 指定本机 Chrome 路径。短片另需 FFmpeg。下列第二条要求输出目录中没有同名影片，既有完整包不需要重渲染。

```sh
node tools/physon_amd/v4_delivery/verify_lab.cjs ARCHIVE
node tools/physon_amd/v4_delivery/render10.cjs ARCHIVE
```


## 6. 云端研究环境和历史顺序

以下路径是 2026-12-27 UTC 的实验记录。不要把新输出写回这些目录。先按工作区说明核对项目环境、空闲进程、锁与预约，在独立副本恢复依赖。实验无需 LLM 或 VLM。

- 计算目录位于 `/opt/explorations/runs/`，本次四个目录为 `physon-v04-wave-20261227`、`physon-v04-wavekit-20261227`、`physon-v04-revision-20261227`、`physon-v04-delivery-20261227`。虚拟环境为 `/opt/explorations/venv`。
- 持久化原件位于 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v04_wave_20261227` 和 `amd_v04_revision_20261227`。前者包含模型、训练缓存、正式输入和评分分片，后者复用前者模型并单独保存新数据与评分。云端已在归档时重新核对 [首轮 172 份](../results/amd_v04_wavekit/inventory.json) 和 [复核 44 份](../results/amd_v04_delivery/inventory.json)，共 3,515,451,744 字节。预测 ZIP 和示例 ZIP 位于 `/mnt/sfs_turbo/explorations/archives/physon-v04-wave-20261227`。
- 需要上游 P0 参考与 P2 任务调度、P3 物理接口、FT2 模型及 [FT7 依赖](FT7-reproduction.md)。以工作目录的 `src` 优先，启动器复用 [launch.py](../tools/physon_amd/v3_p2/launch.py)。首轮与复核分别按 [wave 锁](../results/amd_v04_wave/lock.json) 和 [revision 锁](../results/amd_v04_revision/lock.json) 的 programs 映射恢复源码与协议，核对摘要。离线校验程序不在当时的训练源清单中。
- `W` 和 `S` 指向当前阶段独立的计算、持久化目录。研究脚本还使用 `F7D`、`F7R`、`K7R` 访问历史验收与原预测包。复核及打包通过 `WX`、`SXW` 只读访问 wave 原件，最终导出还依赖 `KIT`、`REV`、`SRV`。旧锁包含父提交文件摘要、权重和时间记录。重新拟合应建立新实验标识与父锁，不能声称新运行具有相同文件哈希。

[首轮队列](../results/amd_v04_wave/) 和 [复核队列](../results/amd_v04_revision/) 中各阶段的 `queue.json` 保存完整作业参数和租用。按各 job 的 arm、seed、est 组成启动器的任务三元组。slots 为上限，必须在锁内二次核实可用性，依赖同一时间序列的子步不拆到不同设备。

|顺序|本次操作|
|---|---|
|1|first 的 warmData 和 prepare 的 baseData 后，由 paper.py 登记开发、校准及训练分片。|
|2|pilot 的 probe8、probe9、probe10 并发。修正 FT10 后单独执行 pilot-r1。旧预检可查提交 d9b9dcd，故障保留在 [原队列](../results/amd_v04_wave/pilot/queue.json)。|
|3|fit 中 tune8 的 0–7、fit9 与 fit10 的 101–108 混合派发。choosewave.py 选取参数，guard 用两个种子执行 qual8、qual9、qual10。|
|4|gatewave.py lock 后才允许 new 生成 paper 与 scene10 的 0–6 分片。gatewave.py panel 核对独立来源。score 含 score8、score9、score10 各 0–15，额外三个工作进程只从当前队列领取未派发作业。overview.py 导出表，correct9.py 单独导出更正表。|
|5|wavekit 的 package_wave.py 构建基础包，qa 以 check8、check9、check10 逐项验包。closekit.py 保管示例并核对原始数据。|
|6|首轮结果封存后，登记独立复核协议。pilotR 之后 tuneR 选取 8 组候选与 1 个 HR 基准，choose8r.py 选定设置，testR 做开发检查。cases8r.py lock 后独立生成 createR 的 0–6，登记 panel，再跑 mainR 的 0–15，report8r.py 导出。|
|7|delivery 的 finalize.py 在只读基础包上追加修正版与新清单。fix8、fix9 隔离验证，wrap.py 合并独立演示。在本地用上述命令验证归档。|

独立包可以完整复演本次示例、替换同格式输入和重算主要验收。Git 与离线包都没有包含云端全部原始训练数据、原始正式轨迹或调度环境。大规模重新训练和独立验收重算是两个层次。

## 7. 从 Git bundle 恢复

以离线 ZIP 的根目录为工作目录，将文件名替换为所附 bundle。下列命令恢复提交和封存标签，不需要认证。SHA-256 清单记录其余文件。验证后应能在独立 clone 得到与源码快照一致的分支头。

```sh
git clone --branch v0.4/physon-transformer BUNDLE_FILE restored
git -C restored fsck --full --no-dangling
git -C restored rev-parse HEAD
git -C restored rev-parse "archive/physon-ft8-10-parallel-20261227^{}"
git -C restored rev-parse "archive/physon-ft7-observer-20261227^{}"
```
