# FT18–20 复算与模型接口

[验收结果](FT18-20-results.md) · [压力和逐构型检查](FT18-20-stress.md) · [两轮交互统计](FT18-20-review.html)

## 1. 仅从 Git 复算

个人仓 `fxilflabur/phyworldmodel`，分支 `v0.4/physon-transformer`，标签 `archive/physon-ft18-20-transfer-20261227`。使用 Python 3 和 NumPy，从仓库根执行，保留断言。数值精度以 CSV 原始列为准。

```sh
python -B tools/physon_amd/v4_release20/verify_all20.py
```

[统一入口](../tools/physon_amd/v4_release20/verify_all20.py) 会读取两份冻结记录和四套内容清单，重算两轮独立单位的误差、双达标数、配对区间及判定，验证额外诊断和交互页。无需登录、联网、下载模型或启动 GPU。脚本按集合区分原始和修正的验收，不将前后两轮构型合并。表中每个独立单位有八个模型种子行，不应逐行当作独立观测做区间估计。

|内容|首轮|复核|
|---|---|---|
|全局设置与权重哈希|[首轮锁](../results/amd_v04_transfer/lock.json)|[复核锁](../results/amd_v04_confirm20/lock.json)|
|正式输入分组及签名|[首轮面板](../results/amd_v04_transfer/panel.json)|[复核面板](../results/amd_v04_confirm20/panel.json)|
|汇总与配对|[主判定](../results/amd_v04_transfer/tables/gates.csv) · [全比较](../results/amd_v04_transfer/tables/paired.csv)|[主判定](../results/amd_v04_confirm20/tables/gates.csv) · [全比较](../results/amd_v04_confirm20/tables/paired.csv)|
|原始分片登记|[首轮库存](../results/amd_v04_transfer/tables/inventory.json)|[复核库存](../results/amd_v04_confirm20/tables/inventory.json)|
|计算回执|[首轮账本](../results/amd_v04_transfer/account)|[复核账本](../results/amd_v04_confirm20/account)|
|SHA-256 文件|[首轮](../results/amd_v04_transfer/SHA256SUMS) · [运行与验包](../results/amd_v04_transferlab/SHA256SUMS)|[复核](../results/amd_v04_confirm20/SHA256SUMS) · [最终交付](../results/amd_v04_release20/SHA256SUMS)|

A、B、P、V 分别指在线运动、结构反演、二维支撑、三维受力。CSV 的 scene 是面板内统计单位的索引，seed 是模型种子，stratum 是时间段、内核点数或加载类型。A 的精确隐藏扰动时刻与原始试件不进 Git。B 的位置主列是侧撞、扭转、交变加载和切除外壳后撞击的等权平均，动作前缀列分别对应单项。V 的两列 twin 支撑损失允许逐个真实内核重算超限率。P 指标必须在每次抽样中重新计算两项同时达标，不能将预先固定的一份胜负向量用于种子重采样。

## 2. 从完整离线包复现

离线 ZIP 展开后，以 README-zh.md 所在目录为根。运行包加上平台依赖可在无网络条件下工作。建议使用 Python 3.11、NumPy、PyTorch 及前代运行依赖。先按外部 .sha256 校验完整 ZIP，内部 SHA256SUMS 逐项校验其余文件。这些是内容哈希。

```sh
python -B source/tools/physon_amd/v4_release20/verify_all20.py --archive . --tests
python -B physon-transfer/transfer20.py --check
python -B physon-followup/revision20.py --check
python -B physon-followup/revision20.py --task late --out late.npz
python -B physon-followup/revision20.py --task infer --sample long --out state.npz
python -B physon-followup/revision20.py --task side --state state.npz --out side.npz
python -B physon-followup/revision20.py --task notch --state state.npz --out notch.npz
python -B physon-followup/revision20.py --task X --out x.npz
python -B physon-followup/revision20.py --task XB --out xb.npz
```

不要使用已有的输出名。第一条展开核查四份原始 ZIP，重新生成统计页面与本地实验室并按字节比较，还会在隔离解释器核查乱序和重复曝光、空探测、时间因果、状态不可变、实际断键后力归零、投影预算和不读取封闭键信息。若要逐个重新检查全部种子，可分别运行以下命令。默认只读取已有记录。

```sh
python -I -B source/tools/physon_amd/v4_release20/contract20.py . --all
python -I -B source/tools/physon_amd/v4_release20/verify_runtime20.py . --all
```

### 固定一份原始状态，分叉执行五种动作

以下代码以 physon-followup 为当前目录。原始 public 只包含已知材料表、质量、位置、初速和带掩码的外壳。内部物性不随外形直接提供。初始 v 是基准撞击条件，动作控制器按分支设置不同的速度和外部激励。保存的估计有独立的身份和内容摘要。FP32 下 CPU 和 GPU 末位可以不同，跨平台不要求状态哈希逐位相同。

```python
from revision20 import FollowUp, arrays, save

lab = FollowUp(seed=101)
public = arrays("first/sample20/long/public.npz")
state = lab.infer(public, (8, 5, 5), "first/sample20/long/survey", "joint")
save("world.npz", state)
for name in ("strike", "side", "twist", "cycle", "notch"):
    track = lab.fork(state, name)
    assert track["parent_digest"] == state["digest"]
    assert not track["violations"].any()
    print(name, track["x"].shape)
```

复核版本的 original、material、links、joint 各表示原估计、只替换材料、只替换初始键和联合估计。选择发生在状态建立时。不能在看到动作结果后把未知标签填回状态。每个动作从同一时刻重新开始，未验证在连续破坏后从已损伤状态执行下一次任务。

要重放首轮三维逐键保护，用 `physon-transfer/transfer20.py`。例如在该目录运行以下命令。

```sh
python -B transfer20.py --task infer --sample long --out original.npz
python -B transfer20.py --task notch --state original.npz --plain --forces --out direct.npz
python -B transfer20.py --task notch --state original.npz --forces --out protected.npz
```

两条分支的初始二值拓扑一致。pair 记录积分时传给结构力累加器的向量长度，loss 为各连接的支撑折损。激励和接触产生的其他力另计。未把复核新拓扑与原三维保护的叠加当作验收结论。

### 交互和视频

直接打开 FT18-20-lab.html。物元和轨迹在本地投影。可旋转三维视角、逐步定位、查看相机包、切换候选、查看隐藏连接、检查双达标散点。三维坐标显示精度 1/2700 初始格距，误差与支撑从显示量化前的数据计算。图中限量标亮最近断裂位置或贡献最高的 30 条连接，指标覆盖全部目标结构键。二维散点中每点一份构型，极端值夹到图框边界，指针读数保留原值。

45 秒无声视频是首轮非测试样本的运动回放与正式汇总，包含 1,080 帧。复核另有 15 秒末次曝光同步对照，包含 360 帧。位置按已记录帧插值，数字取记录时刻。复核新增的迟发样本采用独立演示分区，固定索引 41、时刻 89，未按表现挑选。交互页把两轮样本和统计独立显示。运行 `node tools/physon_amd/v4_release20/check_lab20.cjs ARCHIVE` 可进行浏览器断网回归。需要已安装 playwright-core 并设置 CHROME_BIN。重新编码视频还需要 FFmpeg。

## 3. GPU 效率、计量和归档凭据

### 基线与批量

各基线使用同一方向一张空闲卡，B=64，预热一批，随后连续三个计时批合计 192 例。下列是旧部署路径在新输入流水线上的成本。准备含生成、测量以及各自先行的名义计算，计时调用本身在 GPU 同步边界测量。不能把不同路径的吞吐直接比较为模型加速比。

|路径|准备秒|计时调用秒|计时例/秒|含准备例/秒|峰值 MiB|
|---|---:|---:|---:|---:|---:|
|A · 原观测更新|5.309|1.964|97.74|26.40|1,969|
|B · 原反演与新撞击|1.083|3.050|62.95|46.46|2,213|
|P · 原二维受力|0.531|5.874|32.68|29.98|3,716|
|V · 原三维独立撞击|2.204|1.702|112.84|49.17|800|

训练每个模块比较 32、64、128 的常规执行和 CUDA Graph。固定精度、初态、输入及学习率，4 个预热批和 16 个计时批，检查损失差异后按速率选择。七种新模型都选了 B=128 和 CUDA Graph。拟合为 BF16 混合精度，确认物理计算为严格 FP32。各任务的样本定义不同，训练速率为优化器实际消费的记录数，未计入正式推演。

|新模块|参数量|训练轮数|每轮记录|八种子平均训练记录/秒|
|---|---:|---:|---:|---:|
|FT18 可靠度|85,315|22|10,240|78,475|
|FT19 变尺寸反演|204,139|52|8,192|25,776|
|FT20-P 多时点风险|29,732|18|24,576|35,792|
|FT20-V 三维风险|18,756|18|61,440|72,810|
|探测一致性|28,193|26|5,120|24,981|
|FT18R 截止判断和增量|92,823|22|9,216|57,725|
|FT19R 节点物性修正|95,635|42|9,216|86,703|

### 实际资源

|工作目录|登记租用次数|GPU 小时|实际评分路径|实际积分子步|复用节约步数|
|---|---:|---:|---:|---:|---:|
|首轮|179|3.55515|658,432|99,811,328|14,385,152|
|首轮验包|1|0.03383|另计|另计|—|
|独立复核|71|2.93681|451,584|63,307,776|10,256,384|
|复核验包|1|0.02707|另计|另计|—|
|合计|252|6.55285|1,110,016|163,119,104|24,641,536|

首轮 256 个评分任务、复核 168 个，均为最多 8 卡动态领取。评分队列各耗 938.17 秒和 641.44 秒，包含启动与最后批次。实际评分路径每秒约 701.82、704.01 条，仅评分 GPU 小时为 2.0313、1.3562，每评分 GPU 小时分别执行 324,151、332,984 条。该计数涵盖对照和必要的独立预测副本，不等于独立物体数量。首轮与复核各自只对 2,752 和 2,624 个独立单位作统计。传感重复、反向灵敏度、预热、训练、校准、检查、验包和演示不充当额外评分推演。另计无损探测，首轮真实 11,520 次、名义 46,080 次，复核真实 7,680 次、名义 30,720 次，每向 96 子步。

按取得与释放项目锁的实际时间核算，不将等待空闲设备的时间折成满卡占用。四套账本交叉检查没有同一物理卡重叠租用，252 次均已释放，3 个失败进程计入总时长。实际最高记录显存为 10,623 MiB。无外部 LLM、VLM 或第三方推理调用。

- 复用只涉及同一公开状态的名义探测或分叉前相同的预测。三维将同配置的不同后验合批，在四种已见尺寸、五种动作上用相同输入对照序列执行，关键张量逐值一致。合批耗时为原来的 39.68%，这只适用于该组对照计算。[合批原始回执](../results/amd_v04_transfer/packing) · [选择记录](../results/amd_v04_transfer/packing.json)
- FT18 单独更新 B=64 受扰批次的中位时间为 1.075 秒，旧固定判断为 0.649 秒。在线模型多推进一份无校正名义历史。同一复核数据上 FT18 与 FT18R 则为 1.111、1.114 秒。相机读入与反演还需另计。复核中五个动作对照合批实际为 B=320，不能用该批耗时宣称单一轨迹的加速。
- 二维单独运行时，从公共前缀起累计每条实际所需的路径。同步保护必须包含 LATCH 的预测后缀。复核常规 X 及 XB 各 128 个 B=64 批次，计时中位数为 LATCH 约 1.58 秒、FT17R 约 1.96 秒、FT20-PR 约 2.705 秒。同步方案比 FT17R 约慢 38%，换来更少的逐构型支撑超限。不能只报新增控制器约 1.13 秒的后缀时间。[拆分计时](../results/amd_v04_confirm20/tables/timing.csv) · [重建路径成本](../results/amd_v04_release20/diagnosis.json)

### 模型与演示

最终运行包 688 项，其中 240 份模型权重文件，含本轮新增 40+16 份。父包已有文件逐项保留。两个独立验包过程均从新解压的运行包加载，移除研究环境的 PYTHONPATH，以 `-I -B` 隔离，在 B=64 非测试输入上比对种子 101 的完整数值字段。首轮 17 条路径、187 个字段，复核 13 条路径、137 个字段全部匹配。另在本机 CPU 遍历全部种子，通过盲输入与状态约束检查。[首轮记录](../results/amd_v04_transferlab/qa) · [复核记录](../results/amd_v04_release20/qa)

|私有文件|用途|SHA-256|
|---|---|---|
|physon-ft18-20-complete.zip|首轮推理包|93289983aad181287f8d3e9afdb659eb9c20910917c25f93406df12f5a83a038|
|physon-ft18-20-replays.zip|首轮 49 份演示与参考|51e334bac773db08a1bf73c45cbb4e312294886ede53c790eb06df9120bee3c8|
|physon-ft18-20-final.zip|含首轮接口和复核扩展|4204827432adf19c781546da206250fb2611a7be0a4acb7a3c9a642868a82846|
|physon-ft18-20-late.zip|复核 22 份演示与参考|df84fc55adf3179b3d03cd5dfa0ff90d3a9e4683688adbf39e4421540caeccb5|

两轮云端库存共 751 + 473 份原件，20,443,713,954 字节，导出后逐项重新读取并核对哈希。散列用于数据和代码的一致性验证，没有使用个人私钥进行数字签名。

## 4. 云端目录、执行顺序和复训边界

使用项目虚拟环境 `/opt/explorations/venv`，GPU 回执为 RTX 5090，PyTorch 2.14.1+cu130。计算目录在 `/opt/explorations/runs/` 下，依次为 `physon-v04-transfer-20261227`、`physon-v04-transferlab-20261227`、`physon-v04-confirm20-20261227` 和 `physon-v04-release20-20261227`。模型和原始结果位于 `/mnt/sfs_turbo/explorations/projects/world-model/` 下的 `amd_v04_transfer_20261227` 和 `amd_v04_confirm20_20261227`。四份运行或回放 ZIP 单独保存在 `/mnt/sfs_turbo/explorations/archives/physon-v04-transfer-20261227`。

精确重训还需已冻结的项目环境、前代物理和观测模型、生成器与原始分片。不要把新结果写回锁定目录。W 与 S 指向本次新计算和持久化目录。DVR、SDV、RVJ、SVJ、PREK 依次对应 FT15–17 的首轮计算和数据、复核计算和数据、最终验包目录。XFER、XDATA 对应本轮首批计算、数据目录，KLAB 指首版运行包的验包目录，YWORK、YDATA 对应复核的计算与数据。各 src 在 PYTHONPATH 中由新到旧排列，复用父级 [计算说明](FT15-17-reproduction.md) 的冻结依赖。云端只用专用 SSH 和 GPU 项目锁，启动前两次检查进程、预约、显存、利用率，取得锁后复查，不能用短暂的零利用率替代空闲检查。

1. 首轮从 [协议](FT18-20-protocol.md) 开始。base 对四种父路径单卡预热及吞吐检查，每种 3 个有效计时批、B=64。AB、P、V、E 的缓存和训练均按 init、cache、pilot、fit 划分，开发缓存先行，然后只用开发损失选最佳轮次。A 和 B 是时刻监测与反演，P 和 V 是二维与三维风险，E 只学习初始连接证据。输入编号由 [counts20.py](../tools/physon_amd/v4_transfer/counts20.py) 和 [families20.py](../tools/physon_amd/v4_transfer/families20.py) 决定。历史每条作业三元组、输入版本与硬件记录均在队列和 [版本表](../results/amd_v04_transfer/account/versions.json)。
2. 校准按 [选型记录](../results/amd_v04_transfer/strategy.json) 的哈希定位。FT20-V 额外走 [开发留出](FT20-calibration.md)。先运行 guard 和 empty，再按 seal20.py lock、batch20.py new、seal20.py panel、batch20.py score、export20.py 和原预算核算程序收尾。锁定代码、策略和统计早于确认数据。新实验需使用自己的锁，不可把归档哈希冒充新数据签名。
3. 复核从 [独立登记](FT18-20-recheck.md) 开始。末次判断和材料修正的非测试数据按 init、cache、pilot、fit、tuneab 运行。二维用 probe、prices、margin、finalp、同步参考及额外预留构型，顺序见 [实现说明](FT18-20-recheck-design.md)、[开发余量](FT20-recheck-budget.md) 和 [队列版本表](../results/amd_v04_confirm20/account/versions.json)。其余按 confirm_y20.py select、check 队列、lock、pool_y20.py new、panel、score、export_y20.py 处理。所有随机分区和权重哈希保留在各自的 lock.json。
4. 未把重量级模型、工作缓存、正式盲测标签、原始参考轨迹或凭据放入 Git。私有恢复 ZIP 仅加入两版推理权重、非测试演示、Git 快照和完整 bundle。可复核聚合和运行演示，不能只凭离线包重新生成云端训练记录或逐张量重做整个盲测。

## 5. 异常记录和修正范围

- 初轮预处理曾把含大写字母的队列名交给只接受小写名称的启动器，注册前被拒，未领取卡。按既有约定改名。六项开发保护检查通过后，另补两个全缺测用例。修正只涉及无观测时比较后验的共有列，新增的风险列单独验证。没有改变物理预测。
- 初轮数据导出中旧的提前断裂和新加的早发报警都叫 early。核对了全部 80 份 A 回执，48 列顺序相同，零基列 15 为原提前断裂数，40 为早发报警。旧导出在发现重名时停止，未修改权重、原始结果或评分规则。新导出将前者改称 premature_breaks，后者仍为 early，精确隐藏时刻不写入 Git。旧版在 `48a7769`，修正和原判定在 `6ffd8bf`。
- 首次复核同步参照校准遇到继承的 rule 布尔字段与新增同名方法冲突。三次工作进程非零退出，没有产出有效任务。保留 [失败队列](../results/amd_v04_confirm20/matched/queue.json) 与 `eb61d2d`，方法改名后先单批验证，再完成另外十五批。失败耗时计入 GPU 费用。
- 复核保护检查第一次固定时长等卡到期，未领取 GPU。随后由原有动态调度器继续请求相同的六项检查，未中断共享环境中的其他任务。
