# P2 复验、运行说明与资源记录

[结论与能力边界](Physon-AMD-v0.3-P2验收报告.md) · [主协议](PROTOCOL-v0.3-P2.md) · [补充协议](PROTOCOL-v0.3-P2-review.md) · [SHA256 清单](../results/amd_v03_p2/SHA256SUMS)

## 从 Git 独立复验

在仓库根目录用 Python 3.10 或更新版本运行。前四条只依赖标准库，无需 GPU 和网络。最后一条使用 CPU 上的 PyTorch 与 NumPy。保持 Git 对原始 CSV 的行尾规则，不启用 Python 的 -O。

```powershell
python -B tools/physon_amd/v3_p0/verify_p0.py
python -B tools/physon_amd/v3_p1/check_archive.py
python -B tools/physon_amd/v3_p2/verify_p2.py
python -B tools/physon_amd/v3_p2/extension/verify_review.py
python -B tools/physon_amd/v3_p2/test_invariants.py
```

离线检查重新计算逐种子均值、预算、模型选择差值、计时比、配对判定，并核对阶段先后、训练权重摘要和租约。合成测试覆盖后向历史隔离、投影、P1 输入输出兼容、软硬预算、概率校准与 F1 分式最优解。完整区间需要使用保留在共享盘的场景聚合统计。Git 不包含模型权重、逐样本真值或预测数组。

图表是可离线查看的项目页面。在仓库根目录运行 `python -B tools/physon_amd/v3_p2/refresh_report.py --check` 对照七张源表复查页面数据。可选的浏览器测试使用已安装的 playwright-core，在设置 CHROME_BIN 后运行 `node tools/physon_amd/v3_p2/verify_report.cjs`，覆盖 4 种宽度和 272 种组合。

## 运行位置及版本

- 主运行位于 `/opt/explorations/runs/physon-amd-v03-p2-20261226`，称 W。持久化数据位于 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v03_p2_20261226`，称 S。只读基础输入的父目录 R 为 S 的上一级。
- 复核运行位于主运行路径加 `-review`，使用独立的 W。复核的 PRIMARY 指主运行，E 为 `S/extension`。原训练数据目录为 `R/amd_v03_p0/data_v4`，P1 补丁包为 `R/amd_v03_p1/processed/p1_fine_patches.pt`。
- P0 和 P1 代码根分别为 `/opt/explorations/runs/physon-amd-v03-p0-20261225` 和 `/opt/explorations/runs/physon-amd-v03-p1-20261225`。主运行的 PYTHONPATH 依次包含 W/src 与 P1/src。补充运行依次为 W/src、PRIMARY/src、P1/src、P0/src。补充运行的 downstream.py 单独分派复核任务。
- 云端使用 `/opt/explorations/venv/bin/python`、PyTorch 2.14.1+cu130、NumPy 2.2.6、RTX 5090。训练 BF16 混合精度，物理累积、概率及损失用 FP32，重采样汇总用 FP64。固定共享租约工具的摘要由 [launch.py](../tools/physon_amd/v3_p2/launch.py) 检查。所有 GPU 计算走租约，按本机工作区规则由 Windows PowerShell 经 `ssh 8-gpu` 操作。
- [主数据摘要](../results/amd_v03_p2/dataset.json) 记录输入清单、P1 包及粗模型数据哈希。[主锁定表](../results/amd_v03_p2/seal.json) 保存 45 份权重和 10 份校准摘要，[新增锁定表](../results/amd_v03_p2/extension/locked.json) 保存另外 10 份权重和 5 份校准摘要。主测试和新场景各自锁定后才评分。完整检查共 70 项。

## 在独立目录复现

原目录作为证据保留。新运行分配新的 W 与 S，分别准备 `src, logs, records, protocol, state` 和 `data, work, models, stats` 子目录。仅同步本轮所需 Python 源文件和协议，沿用只读的 P0/P1 来源。提前复查 GPU 进程、预留和磁盘空间。以下命令用于说明阶段与参数，卡数为上限，实际按可用卡分派。先读每一项预热基准，确认同一输入和精度下有收益再沿用图回放参数。

```bash
python -Bu src/prepare.py --workers 24
python -Bu src/launch.py --phase a-bench --jobs cbench:42:1 --slots 1
python -Bu src/launch.py --phase a-fit --jobs AP:all:22,AM:all:18,A1:all:7 --slots 8 --graph AP+AM+A1
python -Bu src/launch.py --phase fm-bench --jobs fbench:42:8,mbench:42:3 --slots 1
python -Bu src/launch.py --phase fm-resume --jobs FC:all:82,FL:all:78,motion:all:16 --slots 8 --graph FC+FL+motion
python -Bu src/launch.py --phase p-bench --jobs pbench:42:1 --slots 1
python -Bu src/launch.py --phase p-fit --jobs policy:all:12 --slots 5 --graph policy
python -Bu src/seal.py
python -Bu src/launch.py --phase test-first --jobs evaluate:42:14,measure:42:11 --slots 1
python -Bu src/launch.py --phase test-rest --jobs measure:43:12,measure:44:12,measure:45:12,measure:46:12,evaluate:43:10,evaluate:44:10,evaluate:45:10,evaluate:46:10 --slots 8
python -Bu src/aggregate.py
```

复核新建独立 W，复制主运行的 launch.py 和 extension 目录下的运行程序到 W/src，复核协议放在 W/protocol，E 下建立 data、models、stats。上面链路的 W 此时作为 PRIMARY。发起新实验时，训练与校准记录直接写入 fm-resume，历史失败无需重演。账务脚本与离线验收器针对这次有重试记录的固定快照，复现时可对照输出的原始结果表。

```bash
python -Bu src/launch.py --phase pair-gen --jobs generate:42:12 --slots 1
python -Bu src/panel.py
python -Bu src/launch.py --phase tbench --jobs tbench:42:8 --slots 1
python -Bu src/launch.py --phase tiny --jobs tiny:all:30 --slots 5 --graph tiny
python -Bu src/launch.py --phase rbench --jobs rbench:42:8 --slots 1
python -Bu src/launch.py --phase newpolicy --jobs newpolicy:all:30 --slots 5 --graph newpolicy
python -Bu src/independent.py
python -Bu src/launch.py --phase review-first --jobs trial:42:14,latency:42:12 --slots 1
python -Bu src/launch.py --phase review-rest --jobs trial:43:14,trial:44:14,trial:45:14,trial:46:14,latency:43:12,latency:44:12,latency:45:12,latency:46:12 --slots 8
python -Bu src/review_tables.py
```

## GPU 效率与重试

各基准用同一组独立训练输入、初始化、优化器和精度，仅对比前向与反向的 CUDA Graph 回放。每个样本数都是预热后实测的训练实例数。单步和 16 步的实例是训练窗口，位置模型为候选块，精细和 Tiny 为训练补丁，选区器为场景时刻。不能把训练实例解释成独立场景数。下表为同步计算循环吞吐，不含捕获、加载与验证。

| 单卡项目 | 批量 | 计时实例 | 常规 / 秒 | 回放 / 秒 | 倍数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单步 A1 | 608 | 12,160 | 128,475 | 289,251 | 2.25 |
| 16 步 AP | 608 | 12,160 | 33,529 | 106,242 | 3.17 |
| 粗隐态双流 QKV | 128 | 4,608 | 9,180 | 9,533 | 1.04 |
| 局部位移解码 | 2,432 | 97,280 | 910,969 | 4,811,990 | 5.28 |
| 选区器 | 96 | 3,456 | 20,572 | 185,469 | 9.02 |
| Tiny | 128 | 7,168 | 43,770 | 182,355 | 4.17 |
| Tiny 匹配选区器 | 96 | 3,456 | 20,656 | 187,887 | 9.10 |

1. 数据准备使用 24 个 CPU 进程，主数据 19.32 秒。主运行先做 1 卡基准，再最多 8 卡按最长任务优先领取。粗模型 15 项任务排队至最后进程退出共 39.70 秒，实际占用 230.06 GPU 秒，每 GPU 小时完成约 235 个粗模型任务。主评估首种子 2 项单卡 35.00 秒，其余 8 项并行 22.53 秒，包含租约、启动、加载与释放。不同队列的工作量不同，不据此推导并行加速比。
2. 第一次精细预检发生已登记空闲卡与加锁卡不一致，未领取任务。第二次在录制注意力时触发了 CPU 索引复制限制。保留 [首次队列](../results/amd_v03_p2/fine-bench/queue.json) 和 [第二次队列](../results/amd_v03_p2/fine-bench-r1/queue.json)。后续若锁分配到新卡，会在保持文件锁时再取两次空闲样本。P2 版注意力把固定索引常驻设备，原始 P1 文件未修改。
3. [首批精细训练](../results/amd_v03_p2/fm-fit/queue.json) 的 8 个已领任务完成 18 轮并写入权重后，导出校准时因缺少 save_json 导入退出，7 项尚未领取。恢复时核实权重读前读后哈希、原 6 组检查点分数与最佳轮次，验证 PR 的最大差 0.000033。8 份权重未重训，只补导出。其余 2 个局部模型与 5 组位置任务正常训练。[恢复队列](../results/amd_v03_p2/fm-resume/queue.json) 为 15/15。两批合计占用 869.11 GPU 秒，每 GPU 小时约 62 个完整任务，包含 10 个断裂模型与 5 个含三臂的位置任务。单次失败过程的纯训练时长无法单独复原，保留为空。
4. 选区训练只有五个独立种子，分别最多用五卡。主选区每种子的训练循环约 0.6 秒，特征与监督生成约 3.4 秒，进一步增加 GPU 不能摊薄这部分成本。主实验 43 次租约共 0.37622 GPU 小时，附加复核 22 次共 0.10297 GPU 小时。总计 **1,725.0709 GPU 秒，约 0.47919 GPU 小时**，包括预检、失败、恢复和测试，不含已有 P0/P1。65 次获取均有释放记录，含非零退出。最高监控显存 7,345 MiB，结束时 8 张卡均显示 0 MiB。未以显存占满或平均功耗作准入条件。

[每阶段效率与卡时](../results/amd_v03_p2/extension/additional/efficiency.csv) · [汇总核对](../results/amd_v03_p2/extension/additional/audit.json) · [单卡原始采样](../results/amd_v03_p2/a-bench/cbench_42.json) · [稀疏计时](../results/amd_v03_p2/analysis/timing_seeds.csv)

监控间隔约 1.5 秒，短任务可能只采到启动、数据传输和释放。表中的 GPU 忙碌率仅用作诊断。实际吞吐使用 CUDA Event 与同步墙钟。队列的 wall_s 从进程派发前开始，不含注册及空闲采样。代码和表格的早期版本分别保留于 4e0d500、656d646、a8e72dd、fa83eaf 及 1ea1fc9，未改写旧记录。
