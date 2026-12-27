# A5 · 证据复核与恢复

[验收报告](ABC-A5-results.md) · [程序锁](../results/abc_a5/records/lock.json) · [证据摘要](../results/abc_a5/SHA256SUMS) · [外部归档清单](../results/abc_a5_delivery/manifest.json)

## 本地复核

在 `research/physon-a-intervention` 分支根目录用 Python 3.10+ 和 NumPy 执行。保留断言。无需 GPU、联网、模型文件或原始求解轨迹。以下命令依次复核运行程序摘要、权重来源、原始评分表、设备锁与释放、统计结果、独立配对抽样和事后分解，并核对执行顺序与离线页。程序通过意味着证据和裁决一致，实验本身可能未达标。

```powershell
python -B -X utf8 tools/physon_amd/abc_a5/verify.py
python -B -X utf8 tools/physon_amd/abc_a5/independent.py
python -B -X utf8 tools/physon_amd/abc_a5/report.py --check
python -B -X utf8 tools/physon_amd/abc_a5/replay.py --check
python -B -X utf8 tools/physon_amd/abc_a5/review.py --check
python -B -X utf8 tools/physon_amd/abc_ac5/verify.py
python -B -X utf8 tools/physon_amd/abc_ac5/independent.py
python -B -X utf8 tools/physon_amd/abc_ac5/report.py --check
python -B -X utf8 tools/physon_amd/abc_ac5/feedback.py --check
python -B -X utf8 tools/physon_amd/abc_ac5/check_continuation.py
python -B -X utf8 tools/physon_amd/abc_ac5/replay.py --check
```

当前轮基于 `2226031cd2dbdf4a3069b1e3d75a0cba9109d41d`。Git 保存程序、协议、已揭晓的逐来源汇总、验收与外部包索引。大规模原始物理标签、模型二进制、临时缓存和认证均不入库。交互页直接在浏览器本地打开。

## 外部归档

|范围|本轮训练权重数|逐文件条目|总包字节|
|---|---:|---:|---:|
|A5|8|313|118131211|
|A5 × C5|0|243|168635595|

- A5 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc5-a-20261227/backup/lab-final.tgz`，SHA-256 为 `c75a22607a9e52c970bddbcfa98f2b0005bfa955b3c964c47e34ca74fa09e677`。
- 联合试验 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc5-j-20261227/backup/lab-final.tgz`，SHA-256 为 `c0a989a122ba3eeefaa8b5eaeac6337f15b79d0e0169c76174a1bcce99cfa2fe`。

```powershell
python -B -X utf8 tools/physon_amd/abc_a5/archive.py D:/explorations/archives/physon-abc5-20261227/a/lab-final.tgz
python -B -X utf8 tools/physon_amd/abc_ac5/archive.py D:/explorations/archives/physon-abc5-20261227/a/extra/lab-final.tgz
```

校验器逐项检查执行脚本快照、程序锁、基线版本、已继承和新训练的权重、每个运行阶段、全部队列和释放记录，不反序列化神经网络。完整 Git 历史另有离线 bundle，先用 git bundle verify 复核，再克隆到新的空目录。

## 在另一个运行根重做

1. 本次运行根为 `/opt/explorations/runs/physon-abc5-a-20261227`，持久根为 `/mnt/sfs_turbo/explorations/projects/physon-abc5-a-20261227`。联合试验的两条路径将 abc5-a 改为 abc5-j。保留封存原件，重做需另建工作根和持久根。遵循项目代理、设备预约和文件锁要求。原执行环境为 Python 3.10、PyTorch 2.14.1+cu130、NumPy 2.2.6、Triton 3.8.0、RTX 5090。正式启动器依赖云端项目的同一版 lease.py 与项目虚拟环境，环境和租用服务本身不在 Git 或离线包内。
2. 新工作根建 base、inherited、versions、records、logs、state。解开归档里的 FT2 发行包至 base，保持 physon-ft 及随包提供的 physon-ft-cuda 路径。三维分支另将 physon-ft18-20-complete.zip 在新 base 下完整解开为 physon-transfer。恢复 inherited。新持久根建 source、cache、models、stats、backup。训练和新测试均从空输出目录开始。将归档 source 中所需的各版 tgz 解至 versions/版本名，将各版本的 records、logs、state 指向新工作根同名目录。
3. 在对应版本目录加载 `. src/env.sh` 后立即把 S 重新导出为新的持久根。核实 W、W0、FT_BASE、S 和 PYTHONPATH。用仓内 replay.py 不带 --check 输出成功队列命令。它只列出命令，须逐阶段在正确版本执行。用项目 [启动器](../tools/physon_amd/v3_p2/launch.py) 依次取得设备锁、复查空闲并显式绑定。成功后才进入下一阶段。打印出的并发数是原实测值，可按当前空闲设备减少。
4. 在校准与检查完成、生成正式来源前，进入最终版本执行 `python -B src/scoring.py` 封存新程序、权重和校准选择。再运行后续队列。训练产生新时间戳、GPU 编号、运行摘要和可能不同的数值，独立保存。本次归档可以复核结果及恢复算法，不承诺不同驱动与硬件上的逐位同一训练。

v01 为主线原接口核验，v02 检查分叉等价，v03、v04 两次预检的原始异常保留，v05 使用双精度延续并生成规划样本。v06 训练排序器及校准。v07 的计分预检使用了缺少重置对照的开发组，v08 改用含全对照的独立 sweep。v09 核验大网格、低载及切槽，v10 封存后制数和评分。

## 主线依赖与交接

基于 [主线封存提交](https://github.com/fxilflabur/phyworldmodel/commit/08d6f9e5afce2f49ebf10cab39d788b4d9c9d0a2) 对应的 physon-ft18-20-complete.zip，摘要 `93289983aad181287f8d3e9afdb659eb9c20910917c25f93406df12f5a83a038`。它只承担运行依赖。保留原归档的层次与文件，使用完整包加载，主线的样本、确认数据与训练面板均不用于本轮试验。

当前分支 [交接清单](../results/abc_a5/records/release.json) 记录所需权重和程序。在 v06 完成 a-cal 后可按以下方式产生新运行的独立交接。依次核对原型代码和模型的 SHA-256，不反序列化来源不明的数据。

```python
from trial import S, RECORD, digest, utc, dump, source, TRANSFER_LOCK
from analysis_shared import details
from choice import calibration as choice
key = "a"
files = {k:h for v in details(RECORD,key+"-fit") for k,h in v["weights"].items()}
assert len(files)==8 and all(digest(S/"models"/k)==h for k,h in files.items())
checks = {i:digest(RECORD/(key+"-"+i)/"queue.json") for i in ("fit","cal")}
shared = ["world.py","materials.py","apparatus.py","evidence.py"] + ["branches.py","scene.py","goals.py","planner.py"]
sample = None
dump(RECORD/"release.json", dict(at=utc(), stage=key, weights=files, shared=shared, program=source(),
     calibration=choice(), mainline=TRANSFER_LOCK, queues=checks, example=sample))
```

## 组合研究恢复

只做状态续算时可直接使用 [从受载的第 44 步继续计算](ABC-AC5-state.md)，无需重放预载或重新反演。

单状态与联合滚动的二乘二配对分解由 [feedback.py](../tools/physon_amd/abc_ac5/feedback.py) 从两个试验的动作序列与成本表重建。只做事后分析。A5 评分的首次设备等待发生在注册前，没有分片回执，保留了原始驱动日志。其后实际执行的 a-confirm 由同一版本的 scale.py 启动，回放清单按原始队列字段选择启动器。

联合另取 j 根目录，提交中同时保存 [联合数据](../results/abc_ac5/decision.json) 和 [归档清单](../results/abc_ac5_delivery/manifest.json)。在 j 根恢复 inherited 下的 16 份权重、S/stats/world44.npz 和 records 下两份交接文件 a-receipt.json、c-receipt.json。精确重做交接时可以直接用本轮两条原始交接及其对应权重。独立重训的模型须另立交接，不可更改旧摘要。v01、v02 与 v05 的三维流程同 A5。v06 验证 C5 状态，不重做反演。v07 校准，v08 完成全对照核查，v09 复核加载强度，v10 封存和确认。正式分支表由 scale.py 在原有项目独占锁和动态领取机制下按积压使用空闲设备。独立脚本只检查样本，不改主线。

另见 [未见复合动作与同形网格诊断](ABC-AC5-checks.md) 和 [单独核对结果](../results/abc_ac5_checks/summary.json)。补充包有独立版本目录和实验账本。只有这个模块需要核对外部补充包，执行如下。

```powershell
python -B -X utf8 tools/physon_amd/abc_ac5_checks/verify.py --archive D:/explorations/archives/physon-abc5-20261227/a/extra/lab-checks.tgz
```
