# A4 · 证据复核与恢复

[验收报告](ABC-A4-results.md) · [程序锁](../results/abc_a4/records/lock.json) · [证据摘要](../results/abc_a4/SHA256SUMS) · [外部归档清单](../results/abc_a4_delivery/manifest.json)

## 本地复核

在 `research/physon-a-intervention` 分支根目录用 Python 3.10+ 和 NumPy 执行。保留断言。无需 GPU、联网、模型文件或原始求解轨迹。以下命令依次复核运行程序摘要、权重来源、原始评分表、设备锁与释放、统计结果、独立配对抽样和事后分解，并核对执行顺序与离线页。程序通过意味着证据和裁决一致，实验本身可能未达标。

```powershell
python -B -X utf8 tools/physon_amd/abc_a4/verify.py
python -B -X utf8 tools/physon_amd/abc_a4/independent.py
python -B -X utf8 tools/physon_amd/abc_a4/report.py --check
python -B -X utf8 tools/physon_amd/abc_a4/replay.py --check
python -B -X utf8 tools/physon_amd/abc_a4/review.py --check
python -B -X utf8 tools/physon_amd/abc_ac4/verify.py
python -B -X utf8 tools/physon_amd/abc_ac4/independent.py
python -B -X utf8 tools/physon_amd/abc_ac4/report.py --check
python -B -X utf8 tools/physon_amd/abc_ac4/replay.py --check
```

当前轮基于 `76070514d9489b5050991a7353f9fa31364b2629`。Git 保存程序、协议、已揭晓的逐来源汇总、验收与外部包索引。大规模原始物理标签、模型二进制、临时缓存和认证均不入库。交互页直接在浏览器本地打开。

## 外部归档

|范围|本轮训练权重数|逐文件条目|总包字节|
|---|---:|---:|---:|
|A4|16|281|32880423|
|A4 × C4|8|396|120250246|

- A4 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc4-a-20261227/backup/lab-final.tgz`，SHA-256 为 `8a2387ff0f13dabd74b118f5d0db83842cc02f1035f7f28181c8a1739922850c`。
- 联合试验 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc4-j-20261227/backup/lab-final.tgz`，SHA-256 为 `7cbaca514948fd4b46f0aff8c3bfc0119cb57036148d7f05df64ff8b5d2fe2b6`。

```powershell
python -B -X utf8 tools/physon_amd/abc_a4/archive.py D:/explorations/archives/physon-abc4-20261227/a/lab-final.tgz
python -B -X utf8 tools/physon_amd/abc_ac4/archive.py D:/explorations/archives/physon-abc4-20261227/a/extra/lab-final.tgz
```

校验器逐项检查执行脚本快照、程序锁、基线版本、已继承和新训练的权重、每个运行阶段、全部队列和释放记录，不反序列化神经网络。完整 Git 历史另有离线 bundle，先用 git bundle verify 复核，再克隆到新的空目录。

## 在另一个运行根重做

1. 本次运行根为 `/opt/explorations/runs/physon-abc4-a-20261227`，持久根为 `/mnt/sfs_turbo/explorations/projects/physon-abc4-a-20261227`。联合试验的两条路径将 abc4-a 改为 abc4-j。保留封存原件，重做需另建工作根和持久根。遵循项目代理、设备预约和文件锁要求。原执行环境为 Python 3.10、PyTorch 2.14.1+cu130、NumPy 2.2.6、Triton 3.8.0、RTX 5090。正式启动器依赖云端项目的同一版 lease.py 与项目虚拟环境，环境和租用服务本身不在 Git 或离线包内。
2. 新工作根建 base、inherited、versions、records、logs、state。解开归档里的 FT2 发行包至 base，保持 physon-ft 及随包提供的 physon-ft-cuda 路径。恢复 inherited。新持久根建 source、cache、models、stats、backup。训练和新测试均从空输出目录开始。将归档 source 中所需的各版 tgz 解至 versions/版本名，将各版本的 records、logs、state 指向新工作根同名目录。
3. 在对应版本目录加载 `. src/env.sh` 后立即把 S 重新导出为新的持久根。核实 W、W0、FT_BASE、S 和 PYTHONPATH。用仓内 replay.py 不带 --check 输出成功队列命令。它只列出命令，须逐阶段在正确版本执行。用项目 [启动器](../tools/physon_amd/v3_p2/launch.py) 依次取得设备锁、复查空闲并显式绑定。成功后才进入下一阶段。打印出的并发数是原实测值，可按当前空闲设备减少。
4. 在校准与检查完成、生成正式来源前，进入最终版本执行 `python -B src/scoring.py` 封存新程序、权重和校准选择。再运行后续队列。训练产生新时间戳、GPU 编号、运行摘要和可能不同的数值，独立保存。本次归档可以复核结果及恢复算法，不承诺不同驱动与硬件上的逐位同一训练。

A4 用 v01 在原始 64 案例分组上核对重放和父模型预测。v02 的掩码合批预检失败，保留并跳过。v03 做等价测速和 37 候选展开。v04 训练两种排序器，v05 校准。v06 封存，完整运行 a-holdout 后再执行 a-confirm。复用 8 份 A2 预测器和 8 份 A3 排序权重。

联合试验在独立 j 根，v01 核对同形和大板、生成策略和校准数据。恢复外部联合包的 inherited（C3 8 份和 C4 16 份权重）、stats 下 60 份公开几何参考和 [receipt.json](../results/abc_ac4/records/receipt.json)。v02 首次风险计价接口失败，保留该次退出。v03 校准，v04 训练停止决策，v05 校准对照和测量次数，v06 独立执行流程预检。v07 执行封存和 j-holdout，再运行 j-confirm 和 j-checks。另见 [联合验收](ABC-AC4-results.md) 和 [外部清单](../results/abc_ac4_delivery/manifest.json)。

[已选动作数值敏感性复核](ABC-AC4-precision.md) 使用单独版本 supp04 和独立的 records、state 与 logs。原始确认表只读。补充包位于 `/mnt/sfs_turbo/explorations/projects/physon-abc4-j-20261227/backup/lab-supp04.tgz`，SHA-256 为 `e983af468a89c696f03039af2a74a8508b14a82007f876fa164a7220f60bbefa`。它不是重新选择动作。检查该历史数值复核在本机用以下命令。

```powershell
python -B -X utf8 tools/physon_amd/abc_ac4_precision/verify.py --archive D:/explorations/archives/physon-abc4-20261227/a/extra/lab-supp04.tgz
```

补充复核需要主确认的原始锁和逐例表。重建时选用新的、独立的版本记录目录。进入补充包的 source/supp04.tgz 解出的版本、确认 S 和 W 指向新根之后，执行 python -B src/downstream.py，并按其 queue.json 运行 j-fine。不会生成新的部署模型。
