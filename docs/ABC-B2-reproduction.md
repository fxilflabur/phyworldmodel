# B2 · 复验、隔离和恢复

[验收](ABC-B2-results.md) · [程序与输入锁](../results/abc_b2/records/lock.json) · [评分与回执](../results/abc_b2/SHA256SUMS) · [外部包逐成员清单](../results/abc_b2_delivery/manifest.json)

## 不需要 GPU 或权重的复验

在本分支根目录用 Python 3.10+ 和 NumPy 执行，不要使用 -O。首条检查程序、权重锁、独立抽样与计分、终点判定、设备租锁和释放。第二条采用原始下标重采样独立复核主比较。表格中按来源聚合的误差不含逐键隐藏参数。科学结论未通过时，复算该负结果仍应成功。

```powershell
python -B -X utf8 tools/physon_amd/abc_b2/verify.py
python -B -X utf8 tools/physon_amd/abc_b2/independent.py
python -B -X utf8 tools/physon_amd/abc_b2r/verify.py
python -B -X utf8 tools/physon_amd/abc_b2r/independent.py
python -B -X utf8 tools/physon_amd/abc_b2/review.py --check
```

独立补验另以 [B2R 协议](ABC-B2R-protocol.md) 和 [B2R 评分记录](../results/abc_b2r/decision.json) 为准。补验程序复用同分支的 FT2 网格、显式推进器与统计库，不依赖其他分支。

## 含权重、旧版代码和访问独立性检查的归档

分支 `research/physon-b-dynamics` 继承 `372e2f5c032e5cc859edc6f657bad3f05e5dc32b`。Git 仅提交本轮独立的代码、协议、评分和复核材料。模型及完整执行日志在新的独立本地和云端归档中。保留上轮未改动的历史，可直接从完整 Git bundle 恢复。

```powershell
python -B -X utf8 tools/physon_amd/abc_b2/archive.py D:/explorations/archives/physon-abc2-20261227/b/lab-final.tgz
python -B -X utf8 tools/physon_amd/abc_b2r/archive.py D:/explorations/archives/physon-abc2-20261227/b/extra/lab-final.tgz
```

上面的命令逐成员复核包与当前 Git 原件、运行代码摘要、基线发行包及新旧模型摘要。初始训练的每条参考轨迹按发生器重建，不在 Git 中保留大规模时序标签。上层目录另有本分支的完整 Git 历史包。

## 在项目环境中独立重做

原运行根为 `/opt/explorations/runs/physon-abc2-b-20261227`，持久根为 `/mnt/sfs_turbo/explorations/projects/physon-abc2-b-20261227`。补验另将末尾日期前的目录名加上 -r，使用独立的命令、状态、记录和持久目录。重做时请使用新的工作根和持久根，不要向已封存根目录回写。按已登记的代理连接和 GPU 授权策略操作。

1. 云端使用项目虚拟环境，Python 3.10、PyTorch 2.14.1+cu130、CUDA 13.0、NumPy 2.2.6。A2 和 B2 的融合算子需 Triton 3.8.0 与 RTX 5090。使用 [项目启动器](../tools/physon_amd/v3_p2/launch.py) 指定的原始 lease.py 和共享 GPU 锁，须核对启动器记录的租用代码摘要。不要绕过设备占用、进程、显存、预约和独占复核。
2. 在新根目录建立 base、inherited、versions、records、logs、state。解开归档中的 FT2 发行包到 base。按归档原样恢复 inherited。新持久目录下建立空 models、stats 和 source。按归档 manifest 的 phases 对应版本将 source 中 tgz 解压到 versions/版本号。每个版本的 records、logs 和 state 指向同一新工作根下对应目录，原执行环境在每个版本中独立记录。进入相应版本执行 `. src/env.sh` 后立刻覆写 S 为新持久路径，再确认 W、S、FT_BASE、PYTHONPATH，不要把新输出写进原任务。
3. 各阶段成功执行列表见 records 中相应的 queue.json。根据 jobs 的 arm、seed、est 排出以逗号拼接的 `名称:编号:估计秒数`，使用 `python -Bu src/launch.py --phase 阶段名 --jobs 任务列表 --slots 并发上限`。单卡测试先行。重做只使用成功的阶段名，保留历史首次退出记录。

4. v01 的 b-probe，v02 的 b-traincheck，v03 的 b-fitdev，v04 的 b-graph，v05 的 b-parity 和 b-fit，v06 的 b-dev2。原 b-dev 因任务编号误用执行失败。v06 执行 `python -B src/scoring.py` 后运行 56 项 b-confirm。

5. 补验采用独立 v01，从本轮 B2 归档中只读取 8 份 joint 权重放入补验 inherited。必须保持父模型和 [parent.py](../tools/physon_amd/abc_b2r/parent.py) 的摘要对应。运行 b-pilot 后执行 `python -B src/downstream.py`，再启动补验的 b-confirm 共 40 项。

重做会产生新的时间戳、任务锁与模型文件。必须在新目录封存并重算，不得改旧清单来容纳新结果。
