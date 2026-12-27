# A3 · 证据复核与恢复

[验收报告](ABC-A3-results.md) · [程序锁](../results/abc_a3/records/lock.json) · [证据摘要](../results/abc_a3/SHA256SUMS) · [外部归档清单](../results/abc_a3_delivery/manifest.json)

## 本地复核

在 `research/physon-a-intervention` 分支根目录用 Python 3.10+ 和 NumPy 执行。保留断言。无需 GPU、联网、模型文件或原始求解轨迹。以下命令依次复核运行程序摘要、权重来源、原始评分表、设备锁与释放、统计结果、独立配对抽样和事后分解，并核对执行顺序与离线页。程序通过意味着证据和裁决一致，实验本身可能未达标。

```powershell
python -B -X utf8 tools/physon_amd/abc_a3/verify.py
python -B -X utf8 tools/physon_amd/abc_a3/independent.py
python -B -X utf8 tools/physon_amd/abc_a3/report.py --check
python -B -X utf8 tools/physon_amd/abc_a3/replay.py --check
python -B -X utf8 tools/physon_amd/abc_a3/review.py --check
python -B -X utf8 tools/physon_amd/abc_ac3/verify.py
python -B -X utf8 tools/physon_amd/abc_ac3/independent.py
python -B -X utf8 tools/physon_amd/abc_ac3/report.py --check
python -B -X utf8 tools/physon_amd/abc_ac3/replay.py --check
```

当前轮基于 `8257d01217c598b0caa72d60e577622179cca8ba`。Git 保存程序、协议、已揭晓的逐来源汇总、验收与外部包索引。大规模原始物理标签、模型二进制、临时缓存和认证均不入库。交互页直接在浏览器本地打开。

## 外部归档

|范围|本轮训练权重数|逐文件条目|总包字节|
|---|---:|---:|---:|
|A3|16|222|21924118|
|A3 × C3|8|223|37922211|

- A3 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc3-a-20261227/backup/lab-final.tgz`，SHA-256 为 `8a88337089214ed1db06f5445895238d684283889d1d1855123af61d9ca932ce`。
- 联合试验 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc3-j-20261227/backup/lab-final.tgz`，SHA-256 为 `d14ac675a31cf4167cbfaf82bafb8374ea549fb8830257b0fff3716a10eeefe1`。

```powershell
python -B -X utf8 tools/physon_amd/abc_a3/archive.py D:/explorations/archives/physon-abc3-20261227/a/lab-final.tgz
python -B -X utf8 tools/physon_amd/abc_ac3/archive.py D:/explorations/archives/physon-abc3-20261227/a/extra/lab-final.tgz
```

校验器逐项检查执行脚本快照、程序锁、基线版本、已继承和新训练的权重、每个运行阶段、全部队列和释放记录，不反序列化神经网络。完整 Git 历史另有离线 bundle，先用 git bundle verify 复核，再克隆到新的空目录。

## 在另一个运行根重做

1. 本次运行根为 `/opt/explorations/runs/physon-abc3-a-20261227`，持久根为 `/mnt/sfs_turbo/explorations/projects/physon-abc3-a-20261227`。联合试验的两条路径将 abc3-a 改为 abc3-j。保留封存原件，重做需另建工作根和持久根。遵循项目代理、设备预约和文件锁要求。原执行环境为 Python 3.10、PyTorch 2.14.1+cu130、NumPy 2.2.6、Triton 3.8.0、RTX 5090。正式启动器依赖云端项目的同一版 lease.py 与项目虚拟环境，环境和租用服务本身不在 Git 或离线包内。
2. 新工作根建 base、inherited、versions、records、logs、state。解开归档里的 FT2 发行包至 base，保持 physon-ft 及随包提供的 physon-ft-cuda 路径。恢复 inherited。新持久根建 source、cache、models、stats、backup。训练和新测试均从空输出目录开始。将归档 source 中所需的各版 tgz 解至 versions/版本名，将各版本的 records、logs、state 指向新工作根同名目录。
3. 在对应版本目录加载 `. src/env.sh` 后立即把 S 重新导出为新的持久根。核实 W、W0、FT_BASE、S 和 PYTHONPATH。用仓内 replay.py 不带 --check 输出成功队列命令。它只列出命令，须逐阶段在正确版本执行。用项目 [启动器](../tools/physon_amd/v3_p2/launch.py) 依次取得设备锁、复查空闲并显式绑定。成功后才进入下一阶段。打印出的并发数是原实测值，可按当前空闲设备减少。
4. 在校准与检查完成、生成正式来源前，进入最终版本执行 `python -B src/scoring.py` 封存新程序、权重和校准选择。再运行后续队列。训练产生新时间戳、GPU 编号、运行摘要和可能不同的数值，独立保存。本次归档可以复核结果及恢复算法，不承诺不同驱动与硬件上的逐位同一训练。

A3 在 v01 跑单卡基准，v02 核对前缀共享、生成训练、开发与校准后果，v03 测速并拟合，v04 校准后封存，生成主面板和外推面板，再运行确认。父权重取上轮 A2 的 8 份 joint。

联合试验独立使用 j 根，在 v02 生成策略材料。在接入前复核 [C3 交接摘要](../results/abc_ac3/records/receipt.json)，从联合归档恢复 inherited 下 16 份只读权重、records/receipt.json。不得读取 C3 训练、校准或确认样本。v03 在新试件上训练目标策略，v05 初版校准失败保留，v06 重做校准，v07 流程核对。v08 封存后依次生成独立确认数据、运行实际决策和敏感性诊断。另见 [联合裁决](../results/abc_ac3/decision.json) 与 [联合外部包清单](../results/abc_ac3_delivery/manifest.json)。
