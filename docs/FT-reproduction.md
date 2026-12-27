# v0.4 · 运行、核验与恢复

2026-12-27 UTC · [架构与结论](FT-status.md) · [逐组查看结果](FT-review.html) · [文件与资源总账](../results/amd_v04_runtime/ledger.json) · [旧版恢复](FT0-snapshot.md)

## 一、直接使用已训练模型

本轮在个人仓库的 `v0.4/physon-transformer` 分支交付源码、协议、统计量、校验器和交互结果页。上游和个人仓库的默认分支均保持原状态。模型包、原始轨迹、各场景真实材料与标签未提交 Git。只需要查看推演时，可以直接打开独立回放。要运行模型，需要单独的权重包。

工作区归档在 `D:\explorations\archives\physon-transformer-20261226`。云端发布归档在 `/mnt/sfs_turbo/explorations/archives/physon-v04-transformer-20261226`。旧架构的权重另有独立目录。文件清单记录完整 SHA-256。

|文件|内容|校验入口|
|---|---|---|
|physon-ft-v0.4.zip|通用 PyTorch 入口、网格、两个输入示例、FT1 与 FT2 各 16 份权重|[通用清单](../results/amd_v04_runtime/package.json)|
|physon-ft-v0.4-cuda.zip|通用包全部文件和可选的 Triton 加速入口|[CUDA 清单](../results/amd_v04_runtime/package-cuda.json)|
|physon-ft-examples.zip|4 份可用于回放的合成示例预测结果|[示例清单](../results/amd_v04_runtime/examples.json)|
|FT-training-checkpoints.zip|FT1 共 40、FT2 共 28、FT3 对照 16，另有 3 份锁|[基础权重](../results/amd_v04_runtime/package.json)|
|FT5-sensor-checkpoints.zip|缺测局部适配的 16 份研究权重|[FT5 备份](../results/amd_v04_runtime/sensor.json)|
|FT6-motion-checkpoints.zip|全参数与自主适配 24 份研究权重|[FT6 备份](../results/amd_v04_runtime/motion.json)|
|p33r-weights-2dbba86.zip|切换前的 64 份旧权重与配置、原始 seal.json|[旧版文件锁](../results/amd_v03_p33r/seal.json)|

将通用包解压，在含有 `manifest.json` 的 `physon-ft` 目录内，使用装有 NumPy 和 PyTorch 的 Python 3.10+ 运行。输出文件名须未被占用。默认设备为 CPU。完整参数见 [输入说明](../tools/physon_amd/v4_runtime/instructions.txt)。

```sh
python -B predict_ft.py --check
python -B predict_ft.py --demo 19 --output ft2_19.npz
python -B predict_ft.py --demo 19 --record-only --output ft2_record_19.npz
python -B predict_ft.py --demo 32 --seed 101 --output ft2_32.npz
python -B predict_ft.py --stage ft1 --demo 19 --output ft1_19.npz
```

自有输入使用 `--input observed.npz`，需与包内网格、键编号一致。每批 1 至 64 例，输入为从第 0 帧到 19 或 32 帧末的物元坐标 x、逐键连续损伤 damage、已观测首断子步 first、已知载荷矩阵 A、幅度 rate 和上升时间 ramp。仍存活的键必须用 257，初始缺口为 0。输入校验拒绝未来首断时刻和额外字段。速度由后向差分计算。第一版不接受图片、非结构网格或任意 3D 物体。

默认 FT2 的 101 号种子用于单例演示。在独立示例上，早起点回写预测并移除了 2,957 条新键，只记组预测 1,569 条而不移除任何键，两条路径的末帧平均物元间距为 0.027043。晚起点 FT2 预测 2,200 条新增断裂。演示没有接入该场景的未来真值，不提供该场景的预测精度。回放用 1/8192 格距量化位移，原始推演与计分使用独立的完整精度数组。

加速包解压到 `physon-ft-cuda`。可先执行 `python -B predict_cuda.py --check` 核对文件。实际加速要求 Linux、RTX 5090、PyTorch 2.14.1+cu130、CUDA 13.0、Triton 3.8.0，在已获准的 GPU 租用环境运行 `python -B predict_cuda.py --demo 19 --output fast.npz`。仅支持 FT2、实际回写、批量 1 或 64。其他情况使用同包的 predict_ft.py。首次编译耗时另计。加速等价范围与原验收分别见 [FT4](FT4-results.md) 与 [FT3](FT3-results.md)。

## 二、不接入云端的核验

在仓库根目录运行。首条仅需 Python 和 NumPy，第二条再检查已提取的本地 ZIP 内容与回放，并执行需要 PyTorch 与 SciPy 的 CPU 合成回归。不得加 `-O`。本地无归档时第一条仍能复核统计、研究决策、来源锁定、全部 GPU 回执和发布清单。

```powershell
python -B -X utf8 tools/physon_amd/v4_runtime/verify_all.py
python -B -X utf8 tools/physon_amd/v4_runtime/verify_all.py --tests --archive 'D:\explorations\archives\physon-transformer-20261226'
```

- [总入口](../tools/physon_amd/v4_runtime/verify_all.py) 会重算主面板及缺测面板的配对置信区间，并用直接索引方式独立复核主要终点。FT3 的逐构型 CSV 保存聚合误差，FT5、FT6 另含每例事件计数。不能凭这些文件重建原始每键真值、初始材料或完整时序。Git 里的 GPU 释放记录可用于核对时长、资源和失败次数，不含访问凭据。
- [交互结果](FT-review.html) 由 build_review.py 将同组同种子数值写入页面。运行 `python -B tools/physon_amd/v4_runtime/build_review.py --check` 会校验页面和表格一致。若单独下载 HTML，交互不需要网络，页尾的报告链接需要同时保留仓库目录。
- 回放需同级的 `physon-ft/mesh.npz` 和 `examples/*.npz`。把通用包和示例包解压到同一空目录后，执行 `python -B tools/physon_amd/v4_runtime/build_replay.py <该目录>`。已有回放时使用 `--check`。生成的 physon-ft-replay.html 可以单独复制打开。完整的 `--archive` 检查还需要上表的七个 ZIP 原件。
- 浏览器回归脚本需要 Node.js、playwright-core 和指向 Chromium 或 Chrome 可执行文件的 CHROME_BIN。分别执行 `node tools/physon_amd/v4_runtime/verify_review.cjs` 和 `node tools/physon_amd/v4_runtime/verify_replay.cjs <归档目录>`。两个页面都在断网模式验证，覆盖结果页 7 种宽度与回放 4 种宽度。

## 三、在具备原始依赖的云端重做

以下用于还原本轮运行顺序。完整复训需要原 P0 参考求解器、P3.2 物理分片、P3.3R 对照和项目 GPU 租用程序。Git 和推演包可以独立核验、推理，不能代替全套训练数据。各轮以新目录启动，绝不把新生成的数据写入已封存目录。选择新运行时，时间戳、设备、记录和随机训练结果都可能改变锁文件哈希。读取原件时核对原锁，重新生成前序时在独立副本中记录并更新下游对新锁的引用，不要关闭哈希检查。

云端原工作目录为 `/opt/explorations/runs/physon-v04-<阶段>-20261226`，持久化训练目录为 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v04_<阶段>_20261226`。阶段名依次为 ft、window、confirm、fast、memory、sensor、motion。runtime 的持久目录例外，使用上文的发布归档目录。FT4、FT4M 的无标签前缀在各自 W/prefixes。FT5、FT6 的原始分片在 W/inputs，模型与计分摘要在 S/models、S/stats。任务盘和共享持久盘性质不同，不能依赖仅在任务盘保留的大文件长期存在。

1. 从 Windows 的项目 PowerShell 包装函数 `ssh 8-gpu` 进入，沿用 [P3.2](P32-reproduction.md) 和 [P3.3R](P33R-reproduction.md) 的云端环境、依赖和锁。使用项目虚拟环境。原 P3.2 的 P32、S32，原 P3.3R 的 PR、SR，原 P3.2X 的 PX、SX 等保持指向正确依赖。保留 CUBLAS_WORKSPACE_CONFIG 为 `:4096:8`。每阶段单独设置 W、S，将新 W/src 放在 PYTHONPATH 最前，按从近到远顺序追加依赖的 src。不能让其他阶段的同名 downstream.py 抢先导入。
2. 逐文件同步下表对应锁里 programs 或 scripts 的程序和协议。src/launch.py 始终采用 [P2 调度器](../tools/physon_amd/v3_p2/launch.py)，FT3 的 src/legacy4.py 来自 [FT1 目录的评估适配器](../tools/physon_amd/v4_ft/legacy4.py)。为 W 准备 records、protocol、src、state、logs、history，为 S 准备 data、models、work、stats。FT2 及之后复用 FT1 的 records/sources.json，复制后核对 SHA-256。FT4 和 FT4M 汇总脚本在各自实现锁定后单独加入。
3. 按 [FT1](FT1-results.md) 及 [FT2](FT2-results.md) 登记的队列复现前两轮。后续使用下表依赖及下列命令。运行前检查 GPU 进程、预约、显存和忙碌率。槽位仅代表并发上限，调度器在领取和持锁后确认空闲。新任务先跑单卡预检，稳定后再扩大。

|阶段|前序环境变量与关键文件|
|---|---|
|FT3 confirm|FT、FS 对应 FT1，FW、WS 对应 FT2。[程序与权重](../results/amd_v04_confirm/lock.json)|
|FT4 fast|继承 FT3 及其依赖，FV、VS 对应 confirm。[实现锁](../results/amd_v04_fast/fast.json)|
|FT4M memory|继承 FT4 及其依赖，FA、AS 对应 fast。[实现锁](../results/amd_v04_memory/lock.json)|
|FT5 sensor|直接继承 confirm 及前序，FV、VS 指向 confirm。[程序与权重](../results/amd_v04_sensor/lock.json)|
|FT6 motion|继承 FT5 及前序，F5、K5 指向 sensor。[程序与权重](../results/amd_v04_motion/lock.json)|

以下代码块使用 Bash。每次切换阶段后进入该阶段的新 W，保留 queue 和 jobs 函数。jobs 只展开任务列表，优先级来自对应 queue.json 的 est。每轮收尾通过 budgetx.py 核对锁、释放回执和轨迹数。

```bash
set -euo pipefail
umask 077
queue() { python -Bu src/launch.py --phase "$1" --jobs "$2" --slots "$3" 2>&1 | tee "logs/$1.log"; }
jobs() { python -c 'import sys; a,b,d,s=sys.argv[1:]; print(",".join(f"{k}:{i}:{s}" for k in a.split("+") for i in range(int(b),int(d)+1)))' "$@"; }
```

**FT3** 先运行严格数值检查和两组受限模型，速度复查成功后再锁定。保留当时成功的阶段名 speed-r1，原失败预检不重复执行。完整计分矩阵见 [matrix4.py](../tools/physon_amd/v4_confirm/matrix4.py)。

```bash
queue pilot pilotMask:101:12 1
queue controls "$(jobs self+now 101 108 85)" 8
queue controls-eval "$(jobs valself+valnow 101 108 58)" 8
queue speed-r1 speed:101:58 1
python -Bu src/holdout4.py lock
queue new "$(jobs new 0 10 7)" 8
python -Bu src/holdout4.py panel
tasks=$(python -c 'print(",".join(f"paired:{i}:{102 if i>=64 else 115 if i%16<8 else 72}" for i in range(80)))')
queue score "$tasks" 8
python -Bu src/summary_ft.py
python -Bu "$PX/src/budgetx.py"
```

**FT4 与 FT4M** 分别在新的 fast 和 memory 目录中执行。分别设置 TRITON_CACHE_DIR 为本阶段 W/state/triton，TORCHINDUCTOR_CACHE_DIR 为 W/state/inductor。第二段需要已通过等价检查的第一段结果。起点前缀的兼容副本是在读取端已锁定时所需的同内容别名。检查程序要求两个文件哈希一致。

```bash
queue profile traceFT:101:11 1
queue ops probeOps:101:18 1
queue traj probeRoll:101:45 1
python -Bu -c 'from validate_fast import lock; lock()'
queue samples independent:0:8 1
queue benchmark "$(jobs independent 101 116 46)" 8
python -Bu src/summarize_fast.py
python -Bu "$PX/src/budgetx.py"
```

```bash
queue dev devMem:101:46 1
python -Bu -c 'from memory4 import lock; lock()'
queue samples prepareMem:0:6 1
cp -n records/samples/prepareMem_0.json records/samples/independent_0.json
cmp records/samples/prepareMem_0.json records/samples/independent_0.json
queue benchmark-r1 "$(jobs mem 101 116 30)" 8
python -Bu src/summarize_mem.py
python -Bu "$PX/src/budgetx.py"
```

**FT5 与 FT6** 两组独立构型，在对应新 W 目录执行。FT6 继承已封存的 FT5 FILL。对比中所有路径均使用相同的物理提交门槛。两轮都先封存，再生成新构型、校验清单和执行评分。

```bash
queue pilot pilotMask:101:18 1
queue learn "$(jobs learnMask 101 108 76)" 8
python -Bu src/source_sensor.py lock
queue new "$(jobs newMask 0 4 16)" 5
python -Bu src/source_sensor.py panel
queue score "$(jobs scoreMask 101 108 85)" 8
python -Bu src/summary_sensor.py
python -Bu "$PX/src/budgetx.py"
```

```bash
mkdir -p inputs
queue pilot pilotAll:101:22 1
queue adapt "$(jobs fitAll 101 108 50)" 8
queue train "$(jobs freeAll+freeFill 101 108 45)" 8
python -Bu src/source_motion.py lock
queue new "$(jobs newMotion 0 4 16)" 5
python -Bu src/source_motion.py panel
queue score "$(jobs scoreMotion 101 108 85)" 8
python -Bu src/summary_motion.py
python -Bu "$PX/src/budgetx.py"
```

## 四、发布边界和失败记录

[build4.py](../tools/physon_amd/v4_runtime/build4.py) 从锁定的 FT1 和 FT2 提取部署权重，单独导出合成前缀和几何类。通用 ZIP 不依赖云端目录。CUDA 附加包由 [build_cuda.py](../tools/physon_amd/v4_runtime/build_cuda.py) 从已核验的通用包和两份合格实现构建，保留原包。[隔离检查](../tools/physon_amd/v4_runtime/cuda_qa.py) 在单卡锁内从 ZIP 解出，清除项目搜索路径，再比较全部 14 个输出字段。[云端回执](../results/amd_v04_runtime/cloud.json) 涵盖 FT1 至 FT3 共 244 个已核验文件，FT5 与 FT6 的模型、原始输入摘要和计分摘要另列。

跨轮核对显示共 177 次租用，全部取得释放回执，同一 GPU 的记录没有重叠。11 次非零退出包括 FT1 的两次数据接口检查、FT3 的一次分配复查以及 FT4M 的 8 个文件名不匹配进程。它们计入资源成本，不计入有效轨迹。正式计分全部完成。新实验只应复现成功路径。归档核验器同时检查原始失败记录，因此不能拿新一轮队列直接覆盖本轮原件。
