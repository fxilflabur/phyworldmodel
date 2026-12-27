# C5 · 证据复核与恢复

[验收报告](ABC-C5-results.md) · [程序锁](../results/abc_c5/records/lock.json) · [证据摘要](../results/abc_c5/SHA256SUMS) · [外部归档清单](../results/abc_c5_delivery/manifest.json)

## 本地复核

在 `research/physon-c-fatigue` 分支根目录用 Python 3.10+ 和 NumPy 执行。保留断言。无需 GPU、联网、模型文件或原始求解轨迹。以下命令依次复核运行程序摘要、权重来源、原始评分表、设备锁与释放、统计结果、独立配对抽样和事后分解，并核对执行顺序与离线页。程序通过意味着证据和裁决一致，实验本身可能未达标。

```powershell
python -B -X utf8 tools/physon_amd/abc_c5/verify.py
python -B -X utf8 tools/physon_amd/abc_c5/independent.py
python -B -X utf8 tools/physon_amd/abc_c5/report.py --check
python -B -X utf8 tools/physon_amd/abc_c5/replay.py --check
python -B -X utf8 tools/physon_amd/abc_c5/review.py --check
```

当前轮基于 `2806daf74eac27c997d4629dd0269cfe23781493`。Git 保存程序、协议、已揭晓的逐来源汇总、验收与外部包索引。大规模原始物理标签、模型二进制、临时缓存和认证均不入库。交互页直接在浏览器本地打开。

## 外部归档

|范围|本轮训练权重数|逐文件条目|总包字节|
|---|---:|---:|---:|
|C5|8|341|67701955|

- C5 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc5-c-20261227/backup/lab-final.tgz`，SHA-256 为 `965932202c0940cd2dae32bd2d9978885b223f6891b0525273806c666234dcb0`。

```powershell
python -B -X utf8 tools/physon_amd/abc_c5/archive.py D:/explorations/archives/physon-abc5-20261227/c/lab-final.tgz
```

校验器逐项检查执行脚本快照、程序锁、基线版本、已继承和新训练的权重、每个运行阶段、全部队列和释放记录，不反序列化神经网络。完整 Git 历史另有离线 bundle，先用 git bundle verify 复核，再克隆到新的空目录。

## 在另一个运行根重做

1. 本次运行根为 `/opt/explorations/runs/physon-abc5-c-20261227`，持久根为 `/mnt/sfs_turbo/explorations/projects/physon-abc5-c-20261227`。保留封存原件，重做需另建工作根和持久根。遵循项目代理、设备预约和文件锁要求。原执行环境为 Python 3.10、PyTorch 2.14.1+cu130、NumPy 2.2.6、Triton 3.8.0、RTX 5090。正式启动器依赖云端项目的同一版 lease.py 与项目虚拟环境，环境和租用服务本身不在 Git 或离线包内。
2. 新工作根建 base、inherited、versions、records、logs、state。解开归档里的 FT2 发行包至 base，保持 physon-ft 及随包提供的 physon-ft-cuda 路径。三维分支另将 physon-ft18-20-complete.zip 在新 base 下完整解开为 physon-transfer。恢复 inherited。新持久根建 source、cache、models、stats、backup。训练和新测试均从空输出目录开始。将归档 source 中所需的各版 tgz 解至 versions/版本名，将各版本的 records、logs、state 指向新工作根同名目录。
3. 在对应版本目录加载 `. src/env.sh` 后立即把 S 重新导出为新的持久根。核实 W、W0、FT_BASE、S 和 PYTHONPATH。用仓内 replay.py 不带 --check 输出成功队列命令。它只列出命令，须逐阶段在正确版本执行。用项目 [启动器](../tools/physon_amd/v3_p2/launch.py) 依次取得设备锁、复查空闲并显式绑定。成功后才进入下一阶段。打印出的并发数是原实测值，可按当前空闲设备减少。
4. 在校准与检查完成、生成正式来源前，进入最终版本执行 `python -B src/scoring.py` 封存新程序、权重和校准选择。再运行后续队列。训练产生新时间戳、GPU 编号、运行摘要和可能不同的数值，独立保存。本次归档可以复核结果及恢复算法，不承诺不同驱动与硬件上的逐位同一训练。

v01 做主线接口与恢复核对，v02 探索初始载荷幅度，v03 产生配对试件，v04 训练 C5 并选轮，v05 选择温度并导出示例状态。v06 封存后产生独立面板、评分。

## 主线依赖与交接

基于 [主线封存提交](https://github.com/fxilflabur/phyworldmodel/commit/08d6f9e5afce2f49ebf10cab39d788b4d9c9d0a2) 对应的 physon-ft18-20-complete.zip，摘要 `93289983aad181287f8d3e9afdb659eb9c20910917c25f93406df12f5a83a038`。它只承担运行依赖。保留原归档的层次与文件，使用完整包加载，主线的样本、确认数据与训练面板均不用于本轮试验。

## 提取可复用的世界状态

在 C5 分支执行以下命令，目录名可替换为新的空位置。它先核对交接摘要，再输出原始状态容器、可直接传给主线 Transfer.fork 的初始 NPZ 与两者的摘要。仅对 NPZ 数组解包，不读取 Python 序列化对象。只读校验可省略 --output。

```powershell
python -B -X utf8 tools/physon_amd/abc_c5/export_state.py D:/explorations/archives/physon-abc5-20261227/c/lab-final.tgz --output D:/explorations/archives/physon-abc5-20261227/shared
```

初始状态里的弱、强两种后续还没有发生。把 ft19-initial.npz 作为主线命令的 --state，使用模型种子 101。world44.npz 的 weak、strong 是已加载第 44 步的两份模型续算快照。需按 [世界状态接口](../tools/physon_amd/abc_c5/world.py) 重新连接相同的网格和 FT10 网络，不能直接交给只接受第零步的 Transfer.fork。两条状态互不覆盖，内部后验概率在 posterior。没有隐藏类别或真实未来。

## 重建交接摘要

当前分支 [交接清单](../results/abc_c5/records/release.json) 记录所需权重和程序。在 v05 完成 c-cal、c-sample 后可按以下方式产生新运行的独立交接。依次核对原型代码和模型的 SHA-256，不反序列化来源不明的数据。

```python
from trial import S, RECORD, digest, utc, dump, source, TRANSFER_LOCK
from analysis_shared import details
from scoring import choice
key = "c"
files = {k:h for v in details(RECORD,key+"-fit") for k,h in v["weights"].items()}
assert len(files)==8 and all(digest(S/"models"/k)==h for k,h in files.items())
checks = {i:digest(RECORD/(key+"-"+i)/"queue.json") for i in ("fit","cal")}
shared = ["world.py","materials.py","apparatus.py","evidence.py"]
sample = digest(S/"stats/world44.npz")
dump(RECORD/"release.json", dict(at=utc(), stage=key, weights=files, shared=shared, program=source(),
     calibration=choice(), mainline=TRANSFER_LOCK, queues=checks, example=sample))
```
