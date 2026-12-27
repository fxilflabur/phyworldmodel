# FT15–17 · 复算、运行包和资源记录

[验收报告](FT15-17-results.md) · [逐构型诊断](FT15-17-stress.md) · [交互统计](FT15-17-review.html)

## 1. 仅使用个人 Git 仓复算

使用 `v0.4/physon-transformer` 的归档版本或标签 `archive/physon-ft15-17-fields-20261227`。以下命令从仓库根运行。统计验证只依赖 Python 3 和 NumPy，保留断言。脚本不读取外部服务，不需要 GPU。

```sh
python -B tools/physon_amd/v4_final17/verify_all17.py
```

- [核验入口](../tools/physon_amd/v4_final17/verify_all17.py) 依次检查四份 SHA-256 清单、上游锚点、模型选择、先锁后制数、逐例覆盖、预算与真实租用账本。按场景和种子重算均值、事件计数、F1、1,008 项配对比较及两轮共十二项主判断。首轮的 X 失败必须保留。可在没有 CUDA、模型和私有数据分片的环境重算。
- 首轮的逐例表按方向、路径拆为 primary 和 controls。复核 R15、R16 每路径两表，R17 三表。每一行包含本面板内的统计单位编号、种子、布局和评价指标。R15 与 R16 的编号共享家族。单个压力分组的位置和误差均不得当作独立分支再次加权。
- 诊断脚本按原始两轴表重新计算 [计数与代价](../results/amd_v04_final17/diagnosis.json)。浏览器统计页是 [生成程序](../tools/physon_amd/v4_final17/board17.py) 将正式表投影为自足 HTML 的结果。校验只读比对，不改工作树。
- 四份清单分别在 [首轮](../results/amd_v04_field/SHA256SUMS)、[首轮验包](../results/amd_v04_fieldkit/SHA256SUMS)、[复核](../results/amd_v04_confirm17/SHA256SUMS) 及 [最终交付](../results/amd_v04_final17/SHA256SUMS)。签名指文件内容哈希及 Git 归档，未使用个人私钥作数字签名。

## 2. 有私有离线归档时

本地使用独立目录 `physon-ft15-17-20261227`。以下假设已展开完整离线 ZIP，当前目录与其中的 README-zh.md 同级。需要 NumPy、PyTorch 及原运行包依赖。保留所有子目录，使用未占用的输出名。

```sh
python -B source/tools/physon_amd/v4_final17/verify_all17.py --archive . --tests
python -B physon-confirm/field17.py --check
python -B physon-confirm/confirm17.py --which flex --out flex.npz
python -B physon-confirm/confirm17.py --which quiet --out quiet.npz
python -B physon-confirm/confirm17.py --which flex --enhanced --out enhanced.npz
python -B physon-confirm/confirm17.py --which X --out x.npz
python -B physon-confirm/confirm17.py --which XB --out xb.npz
```

第一行需要目录内的四份原始运行与回放 ZIP、展开的 physon-confirm、replays、followup 以及本地交互页。测试在隔离的新进程临时解包，检查重复或逆序相机包、错误初态、隐藏材料泄漏、空白回退、首个可见判定、更新后的保持、硬断无力及纯位置路径不读取键状态。仅使用公开接口的 CPU 冒烟可另运行 `python -I -B source/tools/physon_amd/v4_final17/portable17.py .`。本地 [八种子记录](../results/amd_v04_final17/portable.json) 已覆盖所有 64 份新增权重的加载、两种初始估计、门控运动和二维路径。不能把一个演示例的读数计为独立面板结果。

|私有文件|用途|SHA-256|
|---|---|---|
|physon-ft15-17-runtime.zip|未改动的首轮运行包，520 项|b13b391628421069b3db5dce5f4df62b7513f5d4f0251efce9ed3ea7913451f8|
|physon-ft15-17-replays.zip|首轮 37 份演示输出和参考|06287fea80b278730a7e8f46c61c0bfd6825b1b7e88bd6459cfdba4a450ba9c7|
|physon-ft15-17-complete.zip|最终版 561 项，包含首轮及复核入口|315a9d9198abc382e0667c4d1440a92e36a0405950de2209335c7792a5af8e1d|
|physon-ft15-17-followup.zip|复核 18 份独立演示输出和参考|9ebe17c790cd528dd1bd0bbe6398bc1b70b2064247c9294dc51634b8ca90c3cb|

完整运行包有 184 份模型权重文件，其中沿用 120 份旧文件，本轮新增 48 份和 16 份。均以 `weights_only=True` 读取相应新模型。Git 只保存代码、非敏感数值指标、模型摘要和文件哈希。云端独立进程通过 `-I -B` 启动、移除研究目录的 PYTHONPATH，直接从 ZIP 解出运行包，以 B=64 的非测试输入比对相同精度下的数值字段。首轮 [19 条](../results/amd_v04_fieldkit/qa) 与复核 [16 条](../results/amd_v04_final17/qa) 路径全部逐字段匹配。两轮都使用种子 101 做这项云端对照。新包保留父包内每个文件的原始哈希。

### API 与回放

在 physon-confirm 目录中使用标准 Python。也可从外部将该目录加入一个新解释器的模块查找路径。运行参数见 [交付入口](../tools/physon_amd/v4_final17/confirm17.py)。

```python
from confirm17 import Confirmation, load, image, DATES

api = Confirmation(seed=101, device="cpu")
initial = load("trial/public.npz")
estimate = api.infer(initial, "trial/survey")
predictions = {}
for condition in ("quiet", "flex"):
    view = api.stream(initial, "trust", estimate)
    for t in DATES:
        current = view.frame(t, *image("trial/" + condition, t))
    predictions[condition] = view.finish()
```

- 3D 公开初态包括 x、v、mass、materials 与 shell。内核标签为 −1。测量为三相机的 192 × 192 RGB 与深度量化值，深度 0 为缺失。主动探测还包含三个加载方向，不能输入任意尺寸的自然视频。获取估计后可以反复复制起始世界，调用 `stream` 分别推进。首个更新开关在 44 子步判定，未收到该时点时不写局部增量。
- `api.infer(..., enhanced=True)` 显式启用 FT16R。未启用时保留 FT16。门控输出 prob 对应是否做运动更新，反演输出 prob 对应各内部键缺失概率。只打开 `field17.py` 仍得到首轮接口。二维 `api.bonds(prefix, packets, "recheck", links=False)` 运行复核 X，传 True 运行 XB。使用 `"kv"` 为首轮最终参数。
- 浏览器回放从实际推演数组恢复几何。3D 坐标按 1/4000 初始格距、2D 坐标按 1/1200 量化，数值标签在量化前计算。材料图使用独立试件 A、B，初态、外壳和外载完全相同。2D 每子步求全部连接上的指标，图中只标出贡献最高的最多 100 条。24 fps 影片用记录帧间几何插值，断裂按子步显示，没有将图像变形当作推演。
- 可在含 playwright-core 的 Node 环境指定 `CHROME_BIN` 以及模块查找路径，执行 `node tools/physon_amd/v4_final17/check_lab17.cjs ARCHIVE`。测试两个 HTML 的断网加载、六种屏宽、模型切换、旋转、播放、逐表统计和数值哨点。[影片程序](../tools/physon_amd/v4_final17/movie17.cjs) 额外需要 FFmpeg 与未占用的输出名。回放与影片只用非测试演示。

## 3. 计算效率与等价性

云端为 GeForce RTX 5090，PyTorch 2.14.1+cu130。先检查进程、显存、预约与利用率，按项目锁领取空闲卡后复查。首轮每个方向各用一张卡建立独立 B=64 基线，预热一批，连续记录三批，单个方向 192 个有效案例。按独立配置并发，长任务优先，卡空闲后自动领取剩余任务。物理时间步保持顺序。

|方向|准备三批 / 秒|计时三批 / 秒|计时吞吐 / 例每秒|峰值显存 MiB|
|---|---:|---:|---:|---:|
|FT15 原相机运动更新|1.638|1.921|99.97|619|
|FT16 名义内核撞击|1.579|1.813|105.88|239|
|FT17 原二维路径|0.514|4.703|40.83|3,585|

首轮训练分别按批量 32、64、128，复核门控为 64、128、256 试跑。相同模型、精度与实际不同训练行，4 个预热批、16 个测量批。FT15、FT16、FT17 均选 CUDA Graph 与 B=128，FT15R 选 B=256，FT16R 选 B=128。训练用 BF16 混合精度，正式物理推演用严格 FP32。具体曲线、批量、参数量和开发集最佳轮次见 [首轮训练](../results/amd_v04_field/fit) 与 [复核训练](../results/amd_v04_confirm17/fit)。没有调用任何外部 LLM/VLM。

|阶段|GPU 小时|租用次数|评分推演|计入的积分子步|复用节约子步|
|---|---:|---:|---:|---:|---:|
|首轮研究|1.29591|70|193,536|25,001,984|3,670,016|
|首轮隔离验包|0.03883|3|另计|另计|—|
|独立复核|0.78408|41|124,928|17,104,896|11,599,872|
|复核隔离验包|0.02586|3|另计|另计|—|
|合计|2.14468|117|318,464|42,106,880|15,269,888|

只计正式评分路径和真实推进步。制数、预热、训练、校准、开发保护检查、探测和演示不充当额外评分样本。两轮各有 2,688 次真实无损加载和 10,752 次名义加载，每次 96 子步，另计。表内 GPU 小时则覆盖所有登记阶段。峰值显存 7,037 MiB，四本租用记录交叉核对，同一 GPU 上无重叠，所有租用都有释放回执。

|正式评分队列|任务数|卡数|整批秒|实际路径每秒|仅评分 GPU 小时|每评分 GPU 小时实际路径|
|---|---:|---:|---:|---:|---:|---:|
|首轮|64|8|386.65|500.55|0.79697|242,839|
|复核|64|8|292.38|427.28|0.60175|207,609|

每轮构成不同，两行吞吐不能解释为同一方案的加速比。开发集额外核对了两项复用。只计算一次成对内核的名义响应，中位时间 0.4607 → 0.4120 秒。九条二维分支共享第 48 帧之前的相同历史，16.648 → 9.658 秒，节约约 42%。各路径逐张量相同。[等价性与计时](../results/amd_v04_field/speed)

同分布复核 B=64 的路径重构耗时，含其公共计算部分，不含制数、文件读取、预热和计分。原内核反演加后续无校正撞击为 1.012 秒，加入门控为 1.091 秒，加入原更新为 1.122 秒。X 的 LATCH 为 1.574 秒，FT17R 为 1.954 秒，增加约 24%。复用提高整批对照效率，没有使单条预算路径比 LATCH 更快。[首轮计时](../results/amd_v04_field/tables/performance.csv) · [复核细分计时](../results/amd_v04_confirm17/tables/performance.csv)


## 4. 失败与校验记录

1. FT15 开发用例原本要求翻转两轴后检测镜像。两轴同时取反可由合法旋转得到，导致两个保护检查断言失败。首轮 [原始六任务队列](../results/amd_v04_field/test/queue.json) 和提交 `0397358` 保留。只把测试变为一轴反射，在 `d9dd210` 记录修复，[两个受影响的检查](../results/amd_v04_field/test-r1/queue.json) 都通过。训练及正式评测没有因此重跑。
2. 首轮导出工具首次未载入统计模块，随后从锁定前已提交的 `paired17.py` 归档副本载入。复核导入预检也显式核对该副本的 SHA-256，再从原路径读取。它未列入首轮 GPU 运行时 programs，作为 CPU 统计脚本随 Git 清单及早期提交保留。两次正式评分的队列都为 64/64 成功。
3. 同一时刻的非负支撑损失可按整窗张量或只按末帧求和。FP32 加法次序带来微小差异。两轮导出器初版均额外用了 NumPy 默认相对容差 1e-7，绝对容差 1e-5。首轮 409/71,680、复核 208/45,056 超过这项附加检查。最大差异分别为 5、4 个 FP32 浮点间距。保留原来的末帧列，按已冻结 [计量代码](../tools/physon_amd/v4_field/metrics17.py) 的 1e-5 相对与绝对容差核验，外加最多 8 个浮点间距和零值一致检查。没有更改指标、主判定或原始预测。[首轮差异](../results/amd_v04_field/tables/reduction.csv) · [复核差异](../results/amd_v04_confirm17/tables/reduction.csv)
4. 初版汇总程序保留在 `0d6e9b2` 及 `5aec60b`。复核汇总加入上述浮点诊断时末值变量遮蔽了时间数组，导致一次 CPU 校验中止，旧版为 `a847165`。修复仅分开变量名。导出流程在所有输入核验通过后才生成汇总表。全部主比较由原始确认回执和已导出逐例表再在本地独立重算。
5. 复核开发阶段曾报 PyTorch 内核缓存目录缺失。四个开发检查均正常结束。正式制数前在本轮独立目录创建缓存路径，未改变模型或样本。

## 5. 云端封存与重新训练的边界

正式数据在输出时已按哈希扫描。四份 Git 清单校验代码、统计表和回执。离线 ZIP 可运行推演、重建聚合、重播演示并恢复 Git 仓。训练缓存、未知内核正式真值、原始面板及逐块原始结果只保留在项目云端，未打入个人 Git 或用户离线 ZIP。离线验收无法替代重新读取云端原始分片的审计。

- 计算根为 `/opt/explorations/runs/`，阶段目录依次为 `physon-v04-field-20261227`、`physon-v04-fieldkit-20261227`、`physon-v04-confirm17-20261227`、`physon-v04-final17-20261227`。虚拟环境位于 `/opt/explorations/venv`。
- 持久化根为 `/mnt/sfs_turbo/explorations/projects/world-model/`。首轮 `amd_v04_field_20261227` 的 [241 份文件](../results/amd_v04_field/tables/inventory.json) 共 4,872,667,703 字节，复核 `amd_v04_confirm17_20261227` 的 [171 份文件](../results/amd_v04_confirm17/tables/inventory.json) 共 2,299,067,465 字节。运行及演示 ZIP 在 `/mnt/sfs_turbo/explorations/archives/physon-v04-field-20261227`。
- 重新拟合需在全新目录恢复 [前代依赖](FT11-14-reproduction.md)，包括原始参考模型、权重、数据及 [锁调度入口](../tools/physon_amd/v3_p2/launch.py)。W、S 指新计算目录和数据目录。FUS、SFU 指 FT11–14，BR、SB 指 FT11–14 复核。DVR、SDV 指 FT15–17 首轮。RVJ、SVJ 指独立复核。各代 src 在 PYTHONPATH 中按新到旧排列。遵守工作区资源发现与锁要求，不要在已封存目录重跑。
- 首轮各队列按 base、init、cache、pilot、fit、tune0、tune 顺序，`select17.py` 在校准集选择。追加的预算表由 `budget17.py` 汇总，完成 test、测试修正和 speed 检查后再按 `lock17.py` 的 lock、new、panel、score 进入盲评。[版本表](../results/amd_v04_field/account/versions.json) 与各 queue.json 记录源码、任务编号和租用顺序。
- 复核以 joint 缓存共享三维响应。完成 init、cache、pilot、fit、tune 后用 `preflight17.py` 封存策略，四项 test 通过后由 `lockr17.py` 依次 lock、new、panel、score。核对 [版本表](../results/amd_v04_confirm17/account/versions.json)。两轮导出程序均绑定已完成批次的签名。新的实验签名不同，需要另建档案。不能将本次签名复制到新数据充当原始确认。
