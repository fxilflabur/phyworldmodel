# FT7 · 使用、核对与恢复

2026-12-27 UTC · [最终验收](FT7-results.md) · [实验记录](FT7-evidence.md) · [交互结果页](FT7-review.html) · [源代码](../tools/physon_amd/v4_release7/) · [总账](../results/amd_v04_release7/ledger.json)

## 1. 运行已训练的 Observer

本轮继续使用个人仓库 `fxilflabur/phyworldmodel` 的 `v0.4/physon-transformer` 分支，起始提交为 [52a814a](https://github.com/fxilflabur/phyworldmodel/commit/52a814a8e00a94708d7511aa689d765ec9fa510d)。原完整观测的 FT2 入口保持不变。[旧主干与恢复方式](FT0-snapshot.md)

本地模型及演示存放在 `D:\explorations\archives\physon-observer-20261227`，云端归档在 `/mnt/sfs_turbo/explorations/archives/physon-v04-observer-20261227`。Git 保存代码、协议、成对统计、权重哈希和发布回执。权重、独立演示和完整模拟真值没有提交 Git。

|文件|用途|校验|
|---|---|---|
|physon-observer-ft7.zip|可独立部署的网络、物理网格、40 份模型文件和一个示例观测流|[发布清单](../results/amd_v04_release7/package.json)|
|physon-ft7-example.zip|仅一个额外合成构型的 17 条预测轨迹及独立展示参考|[示例清单](../results/amd_v04_release7/examples.json)|
|FT7-observer-lab.html|不需要 Python 即可打开，含主确认、材料辨识和逐键回放|[构建入口](../tools/physon_amd/v4_release7/build_review7.py)|
|FT7-review.html|Git 中可下载的同一结果页，不含演示样本|[交互结果](FT7-review.html)|

将推演 ZIP 解压至空目录，在 physon-observer 文件夹运行。通用版需 Python 3.10+、NumPy 和 PyTorch，默认 CPU、FT2、101 号种子、HR。输出文件名需要未被使用。运行时保留 Python 断言。只使用可信来源且 SHA-256 一致的模型包。

```sh
python -B stream7.py --check
python -B stream7.py --output prediction.npz
python -B stream7.py --positions-only --mode HR --output positions.npz
python -B stream7.py --mode OPEN --output unobserved.npz
python -B stream7.py --mode GR --output no_history.npz
```

有已授权 CUDA 环境时可用 `--device cuda`。仅批量 64、Linux、RTX 5090、PyTorch 2.14.1+cu130、CUDA 13.0、Triton 3.8.0 允许额外启用 `--fast`。首次编译开销另计。单例使用通用版。GPU 在批量 64 的隔离包验证与 CPU 的合成接口验证并不保证另一平台在所有临界断裂上都得到相同的浮点结果。

## 2. 接入自己的观测

```python
from stream7 import Predictor, read_stream

prefix, packets = read_stream("sample.npz")
model = Predictor(parent="FT2", seed=101, mode="HR").start(prefix)
for packet in packets:
    model.advance(packet["frame"])
    before = model.result()
    model.observe(**packet)
    after = model.result()
    print(packet["frame"], after["posterior"][0, 7571], after["count"][0, 7571])

forecast = model.advance(64).result()
print(forecast["x"].shape, forecast["violations"])
```

也可以不使用文件，直接调用 `start(prefix)` 交付起点数据。单次更新只交付当次坐标和可见掩码即可，连接掩码是可选的一对。接收数据前先把世界推到对应时刻，禁止重复、倒退和回灌未来帧。支持在 36、40、44、48 帧末跳过部分观测。正式结论只覆盖注册的时间安排，未验证任意帧连续输入。

|键|形状|含义|
|---|---|---|
|x|B × 33 × 1600 × 2|初始 0 至 32 帧物元坐标，使用中心化参考网格|
|first|B × 15130|已知断裂子步 0–128，0 为初始缺口，未断统一为 257|
|A、rate、ramp|B × 2 × 2、B、B|公开载荷矩阵、幅度与正的上升时间|
|times|T|NPZ 模式使用，允许时间点的严格递增子序列|
|xy、seen|B × T × 1600 × 2、B × T × 1600|位置和布尔可见掩码，单包接口移除 T 维|
|known、broken|各 B × T × 15130|是否观测到该键、是否从中确认断裂。只能报告两端都可见的键|

B 为 1 至 64 个独立场景。物元和键的编号必须与 mesh.npz 相同。观察阶段不接收真实损伤、真实速度、材料参数或未来事件时间。`posterior` 的 5 个分量依次是刚度均值、临界伸长率均值、刚度标准差、临界伸长率标准差和本次漏断概率。后者并非未来断裂概率。结合 `count`、`live` 和 `first` 区分未获得证据、仍在承力或已经断开的键。

`cause` 的 1、2、3 分别代表物理子步提交、外部直接确认、模型推断并补记此前漏断，0 表示没有新增提交。已断键保留最后后验且不再恢复受力。整段输出中 x、v 取接收测量后的状态，pre_x、pre_v 另存更新前状态。各方法的切换与字段详见 [发布说明](../tools/physon_amd/v4_release7/README.txt)。

## 3. 离线复算

在仓库根目录运行。第一条只依赖 NumPy 和标准库，核对各轮哈希、原始回执、重新计算统计和导出页面。第二条再核对原始 ZIP、已解压文件和单例回放，以及需要 PyTorch 和 SciPy 的 CPU 合成回归。不会访问网络或占用 GPU。

```powershell
python -B -X utf8 tools/physon_amd/v4_release7/verify_all7.py
python -B -X utf8 tools/physon_amd/v4_release7/verify_all7.py --tests --archive 'D:\explorations\archives\physon-observer-20261227'
```

- [总入口](../tools/physon_amd/v4_release7/verify_all7.py) 独立核对 4 个阶段的锁与评分顺序、资源、正式样本数、材料和运动误差、F1、成对区间及发布策略。主要置信区间同时使用逐项索引重采样验证。详细模拟分片与任务级计分文件独立保留在云端，Git 中的每例聚合指标不能用来逆推出每条物理键的真实标签。
- 若只有两个 ZIP，先把两个包解压到同一空目录，保留 ZIP 及解出的 physon-observer、demo 两个目录。执行 `python -B tools/physon_amd/v4_release7/build_review7.py --archive <归档目录>` 生成离线实验室。已有时用 `--check` 校验。示例为 4507301 号独立合成场景，不参与训练、模型选择或正式评分。
- 用 Node.js 和 playwright-core 设置 CHROME_BIN 后执行 `node tools/physon_amd/v4_release7/verify_view7.cjs <归档目录>`。浏览器在断网模式下核对 5 种宽度的数值、选键、观测前后、播放与断键来源。图形只画最近邻连线，计数使用全部 15,130 条键。坐标可视化量化单位为 1/8192 格距，数值误差和得分取原始输出。

## 4. 云端原始实验与重做边界

复算已有结果和从零重训的依赖不同。后者需要 [v0.4 既有环境](FT-reproduction.md)、原 P0 网格及求解器、P3.2 的非测试物理分片、冻结的 FT2 和 FT6 权重、FT4/FT4M 的原实现，以及项目的 GPU 预约和租用程序。旧的非测试分片与正式分片的动作展开精度差异已在 [实验记录](FT7-evidence.md) 说明。

原环境的运行目录以 `/opt/explorations/runs/physon-v04-<名称>-20261227` 命名，研究持久目录为 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v04_<名称>_20261227`。名称依次为 observer、ft7b、ft7c、ft7d。release7 的持久端使用本页第一节的发布归档目录。2026-12-27 的原件保持只读。重做时另建独立 W、S，并将该阶段的 src 放在 Python 搜索路径第一位。每阶段从锁的 programs 映射复制必要脚本和协议，不传输凭据或整个工作区。各轮 launch.py 均为 [原项目调度程序](../tools/physon_amd/v3_p2/launch.py)，使用相同的 GPU 锁和设备二次检查。

|阶段|依赖与入口|
|---|---|
|FT7|在 FT6 环境中保留 F6、K6 和全部前序路径，FA、FM 指向 FT4、FT4M。搜索路径从新 src、FM/src、FA/src、F6/src 开始。records/sources.json 按哈希复用 FT1 的索引。详见 [原锁](../results/amd_v04_observer/lock.json)|
|FT7B|F7 与 K7 分别指向 observer 工作、持久目录。[原锁](../results/amd_v04_ft7b/lock.json)|
|FT7C|继承 FT7 与 FT7B，F7B 指向 ft7b 工作目录，复用 separate7.py 的只读加载器。[原锁](../results/amd_v04_ft7c/lock.json)|
|FT7D|继承 FT7、FT7B、FT7C。F7C 与 K7C 指向 ft7c 工作和持久目录。[原锁](../results/amd_v04_ft7d/lock.json)|
|发布|另需 F7D、K7D、K7B 和上版 CPU/CUDA 推演归档。核对 [原始文件清单](../results/amd_v04_release7/inventory.json) 和 [隔离验包](../tools/physon_amd/v4_release7/check_package7.py)|

下列为本次成功路径的顺序。仅在启用 set -euo pipefail 的全新云端项目目录执行，沿用 [前序项目](FT-reproduction.md) 的环境、queue 与 jobs 函数。每轮创建 src、protocol、records、logs、state、history 和对应 S/data、S/models、S/work、S/stats。使用独立的 Triton 缓存。并发槽位为上限，实际取决于当时的可用设备。相同权重和输入仍可能因软件版本、设备、浮点实现不同而在断裂临界点分叉。时间戳、回执和重新训练权重都会改变锁哈希，重做时要在独立副本中记录上游新锁，保留原件的固定哈希，不能关闭来源检查。

```bash
# FT7 采用最终的设备检查与存活键校正。新运行不复演两次旧错误。
env CUDA_VISIBLE_DEVICES="" python -Bu src/inputs7.py
queue speed-r1 pilot7:101:32 1
queue gain "$(jobs gainFT2+gainFT6 0 7 13)" 8
python -Bu src/calibrate7.py gain
queue profile profile7:101:28 1
queue train "$(jobs trainFT2+trainFT6 101 108 60)" 8
queue tune "$(jobs tuneFT2+tuneFT6 0 7 17)" 8
python -Bu src/calibrate7.py tune
queue guard guard7:101:45,guard7:102:45 2
python -Bu src/panel7.py lock
queue new "$(jobs new7 0 6 10)" 7
python -Bu src/panel7.py panel
queue score "$(jobs score7 0 15 72),$(jobs score7 16 31 54)" 8
python -Bu src/summary7.py
python -Bu "$PX/src/budgetx.py"
```

```bash
# FT7B 改用新的工作目录，封存后另放入 finish7b.py 和 close7b.py。
queue pilot probeB:101:42 1
python -Bu src/separate7.py seal
queue new "$(jobs newB 0 4 9)" 5
python -Bu src/separate7.py panel
queue score "$(jobs checkB 0 15 79),$(jobs checkB 16 31 54)" 8
python -Bu src/close7b.py
python -Bu "$PX/src/budgetx.py"
```

```bash
# FT7C 若开发判据不通过，到 decision.json 为止。本轮的 expand 为 true。
queue pilot profileC:101:48 1
queue screen fitC:101:115,fitC:102:115 2
python -Bu src/learn7c.py
python -c 'import json,sys; sys.exit(0 if json.load(open("records/decision.json"))["expand"] else 1)'
queue expand "$(jobs fitC 103 108 110)" 6
queue test trialC:101:33 1
python -Bu src/cases7c.py seal
queue new "$(jobs newC 0 4 10)" 5
python -Bu src/cases7c.py panel
queue score "$(jobs scoreC 0 7 72),$(jobs scoreC 8 15 51)" 8
python -Bu src/summary7c.py
python -Bu "$PX/src/budgetx.py"
```

```bash
# FT7D 不新增训练或调参。
queue pilot dryD:101:28 1
python -Bu src/cases7d.py seal
queue new "$(jobs newD 0 10 10)" 8
python -Bu src/cases7d.py panel
queue score "$(jobs scoreD 0 23 81),$(jobs scoreD 24 31 56)" 8
python -Bu src/summary7d.py
python -Bu "$PX/src/budgetx.py"
```

[发布打包程序](../tools/physon_amd/v4_release7/build7.py) 会核验四轮程序和权重锁，只取前向所需的代码、示例和权重。发布前 QA 使用独立进程、清空项目搜索路径、校验 ZIP 并解压。对应回执分别见 [开发批次动作对齐](../results/amd_v04_release7/release-r1/qaDev_101.json)、[原样正式输入](../results/amd_v04_release7/release-r1/qaMain_101.json)。GPU 资源总账不将这类重复验证与演示计为新增科学样本。核验器按本轮历史检查非零退出记录，不能用新运行覆盖同名证据。
