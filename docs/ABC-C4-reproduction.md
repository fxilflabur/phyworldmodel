# C4 · 证据复核与恢复

[验收报告](ABC-C4-results.md) · [程序锁](../results/abc_c4/records/lock.json) · [证据摘要](../results/abc_c4/SHA256SUMS) · [外部归档清单](../results/abc_c4_delivery/manifest.json)

## 本地复核

在 `research/physon-c-fatigue` 分支根目录用 Python 3.10+ 和 NumPy 执行。保留断言。无需 GPU、联网、模型文件或原始求解轨迹。以下命令依次复核运行程序摘要、权重来源、原始评分表、设备锁与释放、统计结果、独立配对抽样和事后分解，并核对执行顺序与离线页。程序通过意味着证据和裁决一致，实验本身可能未达标。

```powershell
python -B -X utf8 tools/physon_amd/abc_c4/verify.py
python -B -X utf8 tools/physon_amd/abc_c4/independent.py
python -B -X utf8 tools/physon_amd/abc_c4/report.py --check
python -B -X utf8 tools/physon_amd/abc_c4/replay.py --check
python -B -X utf8 tools/physon_amd/abc_c4/review.py --check
```

当前轮基于 `6924eca9b105563dc36510843053fd24e350d112`。Git 保存程序、协议、已揭晓的逐来源汇总、验收与外部包索引。大规模原始物理标签、模型二进制、临时缓存和认证均不入库。交互页直接在浏览器本地打开。

## 外部归档

|范围|本轮训练权重数|逐文件条目|总包字节|
|---|---:|---:|---:|
|C4|16|417|89303396|

- C4 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc4-c-20261227/backup/lab-final.tgz`，SHA-256 为 `0adc1f578bf58b4373d24a1d0cae73d674c7e8bb4e7bd1a10b05866a7ded9325`。

```powershell
python -B -X utf8 tools/physon_amd/abc_c4/archive.py D:/explorations/archives/physon-abc4-20261227/c/lab-final.tgz
```

校验器逐项检查执行脚本快照、程序锁、基线版本、已继承和新训练的权重、每个运行阶段、全部队列和释放记录，不反序列化神经网络。完整 Git 历史另有离线 bundle，先用 git bundle verify 复核，再克隆到新的空目录。

## 在另一个运行根重做

1. 本次运行根为 `/opt/explorations/runs/physon-abc4-c-20261227`，持久根为 `/mnt/sfs_turbo/explorations/projects/physon-abc4-c-20261227`。保留封存原件，重做需另建工作根和持久根。遵循项目代理、设备预约和文件锁要求。原执行环境为 Python 3.10、PyTorch 2.14.1+cu130、NumPy 2.2.6、Triton 3.8.0、RTX 5090。正式启动器依赖云端项目的同一版 lease.py 与项目虚拟环境，环境和租用服务本身不在 Git 或离线包内。
2. 新工作根建 base、inherited、versions、records、logs、state。解开归档里的 FT2 发行包至 base，保持 physon-ft 及随包提供的 physon-ft-cuda 路径。恢复 inherited。新持久根建 source、cache、models、stats、backup。训练和新测试均从空输出目录开始。将归档 source 中所需的各版 tgz 解至 versions/版本名，将各版本的 records、logs、state 指向新工作根同名目录。
3. 在对应版本目录加载 `. src/env.sh` 后立即把 S 重新导出为新的持久根。核实 W、W0、FT_BASE、S 和 PYTHONPATH。用仓内 replay.py 不带 --check 输出成功队列命令。它只列出命令，须逐阶段在正确版本执行。用项目 [启动器](../tools/physon_amd/v3_p2/launch.py) 依次取得设备锁、复查空闲并显式绑定。成功后才进入下一阶段。打印出的并发数是原实测值，可按当前空闲设备减少。
4. 在校准与检查完成、生成正式来源前，进入最终版本执行 `python -B src/scoring.py` 封存新程序、权重和校准选择。再运行后续队列。训练产生新时间戳、GPU 编号、运行摘要和可能不同的数值，独立保存。本次归档可以复核结果及恢复算法，不承诺不同驱动与硬件上的逐位同一训练。

C4 在 v01 核对批量并生成独立试件，v02 构造 60 份公开几何上的标称响应表，v03 用 4096 个来源拟合 8 组材料后验和单值对照。随后交接并执行 v04 校准。v05 封存后依次运行确认数据生成、独立评分与同读数异强度诊断。父模型为上轮 8 份冻结 C3。

新运行交接时，在 v03 下校验全部新权重及标称表。原交接记录为 [release.json](../results/abc_c4/records/release.json)。以下脚本只可在新运行目录执行，原目录已封存。仅交接这些权重、表、公开程序和摘要，其他分支无需读本分支的样本和标签。

```python
from trial import RECORD,S,digest,source,utc,dump
from analysis_shared import details
from atlas import hashes
w = {k:h for j in details(RECORD,"c-fit") for k,h in j["weights"].items()}
assert len(w)==16 and all(digest(S/"models"/k)==h for k,h in w.items())
prior = hashes()
assert all(digest(S/"stats"/k)==h for k,h in prior.items())
q = {k:digest(RECORD/k/"queue.json") for k in ("c-fit","c-atlas","c-prepare")}
dump(RECORD/"release.json",dict(stage="c4",at=utc(),weights=w,atlas=prior,program=source(),queues=q))
```
