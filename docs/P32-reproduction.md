# P3.2 复验与原始记录

[验收结论](P32-acceptance.md) · [程序](../tools/physon_amd/v3_p32/) · [证据](../results/amd_v03_p32/) · [冻结索引](../results/amd_v03_p32/SHA256SUMS)

## 1. 本地无 GPU 验算

在仓库根目录执行。Python 3 与 NumPy 用于验算，合成单测还需要 PyTorch 和 SciPy。原始轨迹、逐键答案、模型权重和本机认证均未入库。

```sh
python -B -X utf8 tools/physon_amd/v3_p32/verify32.py
python -B -X utf8 tools/physon_amd/v3_p32/test_p32.py
python -B -X utf8 tools/physon_amd/v3_p32/report32.py --check
```

验算器核对 SHA-256、锁定顺序、分组、拟合、评分和租用回执，用归档的逐构型汇总重算主比较及 10,000 次配对区间。它不能从汇总表反推每条键的原始标签。HTML 内嵌的数表由 report32.py 从 CSV 提取。浏览器可直接打开下载后的 [P32-review.html](P32-review.html)。安装 playwright-core 并设置 CHROME_BIN 后，可执行 `node tools/physon_amd/v3_p32/verify_report32.cjs` 做四种宽度的离线交互核对。

## 2. 云端依赖与时间顺序

- 运行号 `physon-amd-v03-p32-20261226`，工作目录在 `/opt/explorations/runs/` 下，同名编号的持久目录为 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v03_p32_20261226`。原始数据约 25 GiB，缓存约 5.9 GiB，另有 15 组权重、校准和细粒度统计。请将原件作为只读来源，重做时选独立工作和数据目录。
- 官方实验用 NVIDIA GeForce RTX 5090、PyTorch 2.14.1+cu130、CUDA 13.0。项目虚拟环境、[P2 的调度器](../tools/physon_amd/v3_p2/launch.py)、固定哈希的项目租用脚本、P0 的 pd_reference_v4.py 和首场景网格、P1/P2 依赖、P3.1 的模型与锁是所需外部条件。只有 Git 无法复建所有前序模型。继承 [P3.1 环境](P31-reproduction.md)。不修改系统 Python、他人任务或共享权重。
- 协议提交 fae810c。初始参考和传输复核 b396970、2c311be。接口及失败探针 a13bf80，缓存修复和训练协议 0642cba。正式拟合 3d7d361。精度问题 7b390bd、确定性修复 8e6ca85。正式计分与校准 ee6dbd4。[锁](../results/amd_v03_p32/freeze.json)建立在测试制数前，[面板](../results/amd_v03_p32/panel.json)生成后两份索引于 d0ee637 一并提交，随后开始独立测试。
- 20 个队列的实际程序版本见 [versions.json](../results/amd_v03_p32/account/versions.json) 和各队列 queue.json。预检中有两次非零退出，分别为 [bench](../results/amd_v03_p32/bench/queue.json) 和 [invariant](../results/amd_v03_p32/invariant/queue.json)。下方使用修复后的最终程序，不复演故障，也不重复旧版速度探针。版本、时间、设备和任务分配都会改变新运行的记录哈希。保留新旧差别。

## 3. 另起运行

以下为同一项目云端 Linux Shell 内的命令，Windows 通过约定的 `ssh 8-gpu` 和专用代理进入。仅在新的空目录运行。预先按清单同步本仓的 v3_p32 中 .py 文件至新工作目录的 src，另复制 v3_p2/launch.py 至 src。把 [主协议](PROTOCOL-v0.3-P32.md)、[测量细则](P32-measurement.md)、[评分补充](P32-scoring.md) 和 [attention.json](../results/amd_v03_p31/attention.json) 原名放入 protocol。用原项目锁前后复查进程、预约、显存和利用率，调度器只在符合条件的卡上领取独立任务。不要传整个工作区。

```bash
set -euo pipefail
umask 077
export PATH=/opt/explorations/venv/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export R=/mnt/sfs_turbo/explorations/projects/world-model
base=/opt/explorations/runs
export P0=$base/physon-amd-v03-p0-20261225 P1=$base/physon-amd-v03-p1-20261225
export P2=$base/physon-amd-v03-p2-20261226 Q=$R/amd_v03_p2_20261226
export P31=$base/physon-amd-v03-p31-20261226 S31=$R/amd_v03_p31_20261226
export W=$base/physon-amd-v03-p32-replica S=$R/amd_v03_p32_replica
export PYTHONPATH=$W/src:$P31/src:$P2/src:$P1/src:$P0/src
cd "$W"
test -f src/launch.py && test -f protocol/attention.json
mkdir records state logs history "$S"
mkdir "$S"/{data,models,work,stats}
queue() { python -Bu src/launch.py --phase "$1" --jobs "$2" --slots "$3" 2>&1 | tee "logs/$1.log"; }
queue ref-base generate:0:5 1
queue ref-copy generate:1:5 1
queue ref-data generate:2:6,generate:3:6,generate:4:6,generate:5:6,generate:6:6,generate:7:6,generate:8:6,generate:9:6,generate:10:6 8
queue cache-base cache:0:5 1
queue cache cache:1:8,cache:2:8,cache:3:8,cache:4:8,cache:5:8,cache:6:8,cache:7:8,cache:8:8 8
queue audit audit:42:5 1
queue bench-r1 benchFit:42:1 1
queue smoke smokeT:42:12,smokeD:42:10,smokeR:42:8 3
queue fit fitT:all:30,fitD:all:28,fitR:all:27 8
queue invariant-strict invariant:42:2 1
queue speed-strict speed:42:25 1
queue tune tuneT:all:90,tuneD:all:84,tuneR:all:80 8
queue metric-check diagCheck:42:5 1
python -Bu src/gate32.py lock
queue test-data generate:11:5,generate:12:5,generate:13:5,generate:14:5,generate:15:5 5
python -Bu src/gate32.py panel
queue score scoreT:all:75,scoreD:all:68,scoreR:all:66 8
queue diag diagT:all:70,diagD:all:65,diagR:all:60 8
python -Bu src/gate32.py check
python -Bu src/analysis32.py
python -Bu src/robust32.py
python -Bu src/account32.py
```

all 代表种子 42–46，第三段数字用于预计耗时排序。score 每个构型执行 8 条路径，diag 另执行 6 条。制数采用 16 个不同场景一批，正式评分固定 64 个，禁用未来真值。首次试验只在开发集采用真实拓扑，正式计分入口只传入因果前缀和外部加载。释放修正用独立来源拟合。完整还原执行记录需查 [队列与计时](../results/amd_v03_p32/account/queues.csv)、[锁回执](../results/amd_v03_p32/account/leases.csv) 和云端 state 下的采样。计费口径是项目锁持有秒数之和，包括初始化与失败。队列 dispatch_s 不含跨阶段人工审计及全部锁前等待。
