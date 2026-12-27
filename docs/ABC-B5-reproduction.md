# B5 · 证据复核与恢复

[验收报告](ABC-B5-results.md) · [程序锁](../results/abc_b5/records/lock.json) · [证据摘要](../results/abc_b5/SHA256SUMS) · [外部归档清单](../results/abc_b5_delivery/manifest.json)

## 本地复核

在 `research/physon-b-dynamics` 分支根目录用 Python 3.10+ 和 NumPy 执行。保留断言。无需 GPU、联网、模型文件或原始求解轨迹。以下命令依次复核运行程序摘要、权重来源、原始评分表、设备锁与释放、统计结果、独立配对抽样和事后分解，并核对执行顺序与离线页。程序通过意味着证据和裁决一致，实验本身可能未达标。

```powershell
python -B -X utf8 tools/physon_amd/abc_b5/verify.py
python -B -X utf8 tools/physon_amd/abc_b5/independent.py
python -B -X utf8 tools/physon_amd/abc_b5/report.py --check
python -B -X utf8 tools/physon_amd/abc_b5/replay.py --check
python -B -X utf8 tools/physon_amd/abc_b5/review.py --check
```

当前轮基于 `63b2b3f57e47163c0d9897920013b39924b5dada`。Git 保存程序、协议、已揭晓的逐来源汇总、验收与外部包索引。大规模原始物理标签、模型二进制、临时缓存和认证均不入库。交互页直接在浏览器本地打开。

## 外部归档

|范围|本轮训练权重数|逐文件条目|总包字节|
|---|---:|---:|---:|
|B5|16|258|38773573|

- B5 云端包为 `/mnt/sfs_turbo/explorations/projects/physon-abc5-b-20261227/backup/lab-final.tgz`，SHA-256 为 `4aa188e8125adc6db6773e07d0b17e063997bc029a2b8ab00b6f454b407921da`。

```powershell
python -B -X utf8 tools/physon_amd/abc_b5/archive.py D:/explorations/archives/physon-abc5-20261227/b/lab-final.tgz
```

校验器逐项检查执行脚本快照、程序锁、基线版本、已继承和新训练的权重、每个运行阶段、全部队列和释放记录，不反序列化神经网络。完整 Git 历史另有离线 bundle，先用 git bundle verify 复核，再克隆到新的空目录。

## 在另一个运行根重做

1. 本次运行根为 `/opt/explorations/runs/physon-abc5-b-20261227`，持久根为 `/mnt/sfs_turbo/explorations/projects/physon-abc5-b-20261227`。保留封存原件，重做需另建工作根和持久根。遵循项目代理、设备预约和文件锁要求。原执行环境为 Python 3.10、PyTorch 2.14.1+cu130、NumPy 2.2.6、Triton 3.8.0、RTX 5090。正式启动器依赖云端项目的同一版 lease.py 与项目虚拟环境，环境和租用服务本身不在 Git 或离线包内。
2. 新工作根建 base、inherited、versions、records、logs、state。解开归档里的 FT2 发行包至 base，保持 physon-ft 及随包提供的 physon-ft-cuda 路径。三维分支另将 physon-ft18-20-complete.zip 在新 base 下完整解开为 physon-transfer。恢复 inherited。新持久根建 source、cache、models、stats、backup。训练和新测试均从空输出目录开始。将归档 source 中所需的各版 tgz 解至 versions/版本名，将各版本的 records、logs、state 指向新工作根同名目录。
3. 在对应版本目录加载 `. src/env.sh` 后立即把 S 重新导出为新的持久根。核实 W、W0、FT_BASE、S 和 PYTHONPATH。用仓内 replay.py 不带 --check 输出成功队列命令。它只列出命令，须逐阶段在正确版本执行。用项目 [启动器](../tools/physon_amd/v3_p2/launch.py) 依次取得设备锁、复查空闲并显式绑定。成功后才进入下一阶段。打印出的并发数是原实测值，可按当前空闲设备减少。
4. 在校准与检查完成、生成正式来源前，进入最终版本执行 `python -B src/scoring.py` 封存新程序、权重和校准选择。再运行后续队列。训练产生新时间戳、GPU 编号、运行摘要和可能不同的数值，独立保存。本次归档可以复核结果及恢复算法，不承诺不同驱动与硬件上的逐位同一训练。

从 B4 归档恢复上一轮解耦 Transformer 的 k 和 e 权重共 16 份。v01 查主干一致性与速度，v02 建立因果风险训练集并拟合 8 个种子的两套时序注意力头。v03 校准阈值，v04 按评分脚本封存后确认，软衰减作附加对照。在线运行不恢复任何一份参考轨迹。

主分组只使用因果修正。恢复时应同时保留原 B3 的架构和校准强度。基准与学习数据直接从来源命名空间重建。
