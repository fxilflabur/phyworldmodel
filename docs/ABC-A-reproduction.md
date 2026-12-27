# A 分支的复验与恢复

[验收报告](ABC-A-results.md) · [实验协议](ABC-A-protocol.md) · [数据清单](../results/abc_a/SHA256SUMS) · [外部包清单](../results/abc_a_delivery/manifest.json)

## 只用 Git 副本复核

在本分支仓库根目录运行，需要 Python 3.10 以上及 NumPy。保留断言，不要加 -O。复验不连接云端，不占用 GPU，不需要训练权重。主程序重新检查来源锁与租用、释放时间、采样、物理检查、模型文件摘要、每份压缩表的行数和摘要，并按正式口径复算判断。第二个入口使用独立的直接索引法重采样。科学判定为未通过时，只要重算结果和封存记录一致，复验本身仍会成功。

```powershell
python -B -X utf8 tools/physon_amd/abc_a/verify.py
python -B -X utf8 tools/physon_amd/abc_a/independent.py
python -B -X utf8 tools/physon_amd/abc_a/review.py --check
```

交互页已内嵌一个独立开发样例的可视化数据。验页时校验其中的示例摘要，并从 28 个评分任务重新计算曲线。若已解出外部包，可在仓库根目录执行 `python -B -X utf8 tools/physon_amd/abc_a/replay.py 已解包目录/stats/fourway.npz --check` 对照原始点位置与断裂计数，验证整份回放。

## 带模型、源文件与日志的外部归档

个人分支为 `research/physon-a-intervention`。祖先提交为 `b1c9bdb70b4f6edee4af08bde7754b693bf8f086`。Git 只保存程序、协议、分组误差、指标和复核材料。原始训练权重、CUDA 缓存、访问凭据均未提交。工作树以外另存该分支的完整 Git bundle 和研究包。云端研究包为 `/mnt/sfs_turbo/explorations/projects/physon-abc-a-20261227/backup/lab-final.tgz`。本机目录是 `D:/explorations/archives/physon-abc-20261227/a`。

```powershell
python -B -X utf8 tools/physon_amd/abc_a/archive.py D:/explorations/archives/physon-abc-20261227/a/lab-final.tgz
```

校验器逐成员核对原始代码快照、基线 FT2 发行包、模型文件、正式评分和失败回执。不要向原运行目录解包。归档保留训练完成的权重和可复算的汇总误差，原始每子步真值随批次在线生成，没有保存海量逐键真值。

## 在项目云端重做

采用项目现有 Python 3.10 虚拟环境、PyTorch 2.14.1+cu130、CUDA 13.0、NumPy 2.2.6、RTX 5090。A 的加速路径同时需要 Triton 3.8.0。所有调用均经指定 Windows 代理进入项目主机。先检查进程、预约、显存及 GPU 锁。调度器使用现有 `/opt/explorations/runs/wm04-realscene02-pilot-20261225/source/lease.py`，预期摘要见 [launch.py](../tools/physon_amd/v3_p2/launch.py)。这是外部项目依赖，不要关闭校验或用系统 Python 替代。

1. 在新的运行根下准备 base、records、logs、state、versions 和独立持久目录 S。将外部包里的 physon-ft-v0.4.zip 解到 base，A 还需要对应 CUDA 包。S 下建立空的 models、stats。不要复用归档内已评分的目录。
2. 按外部清单 phases 对应的版本将 source 中各压缩包解到 versions/版本。各版本的 records、logs、state 分别链接至同一分支新运行根的同名空目录。进入该版本，执行 `. src/env.sh` 后立刻覆盖 S 为新路径，确认 W、FT_BASE 和 S 指向新任务，保持 PYTHONPATH 中该版本 src 位于最前。同一组实验的冻结、生成与评分应使用同一版本。
3. 一个任务以 `名:编号:估计秒数` 表示，多任务以逗号分隔。执行 `python -Bu src/launch.py --phase 阶段 --slots 并发上限 --jobs 任务列表`。每个阶段的实际列表、顺序和租用回执见 [records](../results/abc_a/records/)。先用单卡预检，后续按可用卡动态领取，避免改动其他任务。只重做成功的执行阶段，已知的预检失败保留为历史证据。

4. v02 执行 a-bench2，v03 运行 a-grid，v04 依次执行 a-speed、a-fitdev 与 a-fit。v05 用 a-fast 进行通用/加速路径对照。v06 的 a-dev 执行四个开发批次。进入 v07 后执行 `python -B src/score.py` 核对权重、标定控制、隔离及程序摘要。写锁成功后才允许 a-confirm 的 0–27 号评分，再用 a-demo 的 101 号开发样本任务生成四路回放。a-bench 首次失败和回放等待超时的原日志保留在外部包。

5. 在 v07 中从 records/lock.json 读取已封存权重和任务设置。正式数据与回放严格分开。源文件由 pack.py 生成最小执行包，当前分支包含正式版本，较早批次应使用外部归档对应的 source 文件。四路回放的原始 NPZ 在外部包 stats 目录下。

训练和确认来源按协议的独立索引重新生成。重做得到新的时间戳、模型、选择记录和程序锁，即使相同硬件也要重新核对差异。不要把重跑结果写回本轮原件。
