# P3.0 / P3.1 复验与复现

[验收报告](P31-acceptance.md) · [实测图表](P31-review.html) · [执行协议](PROTOCOL-v0.3-P31.md) · [计时与评分细则](P31-measurement.md) · [首轮矩阵](P3-first-matrix.json) · [文件清单](../results/amd_v03_p31/SHA256SUMS)

## 在普通工作站上复验

在仓库根目录运行。第一条用 NumPy 读取去掉轨迹与真值的场景误差表，独立重算主对照、10,000 次配对抽样、尾部指标、性能预算与最终选择。第二条只读复验补充的 50,000 次敏感性抽样，不修改正式判据。第三条检查报告里的数据是否和归档表一致。第四条测试合成输入与几何不变量，依赖 CPU 上的 PyTorch 和 NumPy。最后一条复核原设计参数。不要用 Python 的 -O。

```powershell
python -B tools/physon_amd/v3_p31/verify31.py
python -B tools/physon_amd/v3_p31/sensitivity31.py --check
python -B tools/physon_amd/v3_p31/report31.py --check
python -B tools/physon_amd/v3_p31/test_p31.py
python -B tools/physon_amd/plans/check_p3.py --meta
```

可选浏览器检查使用本机 playwright-core 与 CHROME_BIN，执行 `node tools/physon_amd/v3_p31/verify_report31.cjs`。图表可离线打开，无需安装网页依赖。

## 已封存的输入与运行号

| 名称 | 内容 |
| --- | --- |
| W | `/opt/explorations/runs/physon-amd-v03-p31-20261226`，本轮源码、GPU 租约、日志、汇总 |
| S | `/mnt/sfs_turbo/explorations/projects/world-model/amd_v03_p31_20261226`，本轮权重、面板、工作缓存和场景统计 |
| R | `/mnt/sfs_turbo/explorations/projects/world-model`，只读输入的父目录 |
| Q | `R/amd_v03_p2_20261226`，已验收 AP、FC、Tiny、选区器和粗网格包 |
| P2 | `/opt/explorations/runs/physon-amd-v03-p2-20261226`，另读同级后缀 -review 的复核源码 |
| P1 / P0 | `/opt/explorations/runs/physon-amd-v03-p1-20261225` 与 `/opt/explorations/runs/physon-amd-v03-p0-20261225` |

完整拟合和前向需已授权的云端数据与权重。Git 保存配置、验证程序、源码与汇总，原始状态、训练权重、逐例预测、测试标签和认证材料不随 Git 分发。正式训练只将 Q 中 0–607 的训练来源、716–792 的验证来源搬入显存。历史文件摘要用于校验完整性。新确认集在选模和锁定之后才生成，与原 P2 测试数据分开。第 24 帧末在求解器内复制坐标、速度、损伤、存活键和时钟后从同一点分叉，保持加载不等于撤去外力。

## 云端流程

以下为复现说明。原始 W 和 S 不可用作新运行输出，需指定新的独立目录。按工作区规则经专用代理进入 8-gpu，先复查卡上进程、占用与预约。Python 使用 `/opt/explorations/venv/bin/python`。导出上表路径变量，将 W/src、P2/src、P1/src、P0/src 按此顺序加入 PYTHONPATH。禁用用户站点和字节码写入，OMP、OpenBLAS、MKL 初始线程数设为 1。W 下准备 src、protocol、records、logs、state，S 下准备 data、work、models、stats。把 v3_p31 的运行程序和 P2 版 launch.py 放入 W/src，执行协议、计时细则和 P3-first-matrix.json 放入 W/protocol。不得复用旧 recipe、选择和测试结果。GPU 任务均由 [已验收的调度器](../tools/physon_amd/v3_p2/launch.py) 读取项目锁并在加锁后再次检查，显式绑定 GPU UUID。独立任务按预计时长降序分派。

### 接口与单卡基准

```bash
python -Bu src/checks31.py
python -Bu src/launch.py --phase interfaces-r1 --jobs wiring:42:1 --slots 1
python -Bu src/launch.py --phase bench --jobs benchG:42:45,benchT:42:28,benchD:42:15,benchR:42:12,benchF:42:5 --slots 1
python -Bu src/launch.py --phase kernel --jobs benchKernel:42:1 --slots 1
python -Bu src/freeze31.py recipe
python -Bu src/launch.py --phase interfaces-final --jobs wiring:42:1 --slots 1
python -Bu src/launch.py --phase pilot --jobs pilotG:42:5,pilotT:42:4,pilotD:42:3,pilotR:42:2,pilotF:42:1 --slots 5
python -Bu src/freeze31.py pilot
```

最初接口检查失败保留在 492dadb。历史窗口最后一帧切片的跨批步幅不同，触发浮点路径差异。改为连续布局后，禁用新增模块逐值复原 AP。f128e1b 保存常规注意力和微批对照，c505e57 保存最终实现与冒烟记录。复现不需要重演失败。只读校验器保留了本次失败记录与最初结果之间的对应关系。

### 拟合、锁点和测试

```bash
python -Bu src/launch.py --phase fit --jobs fitG:all:760,fitT:all:230,fitD:all:93,fitR:all:60,fitF:all:13,fitAP:all:1 --slots 8
python -Bu src/launch.py --phase dev-replay --jobs inferenceCheck:42:15 --slots 1
python -Bu src/freeze31.py choose
```

本次 choice.json 的 diagnostic_Tnow 为真，在锁定前通过 `python -Bu src/launch.py --phase now --jobs fitTnow:all:100 --slots 5` 完成只读当前向量的同结构对照。它不参与非 T 模型选择。工具按已确认的程序摘要与模型哈希验证锁点。下方评分参数对应已触发 Tnow 的本次运行。如果在独立复现时没有触发，则去掉 scoreTnow:all:3。

```bash
python -Bu src/freeze31.py lock
python -Bu src/launch.py --phase generate --jobs generate:42:1 --slots 1
python -Bu src/panel31.py
python -Bu src/launch.py --phase score --jobs scoreG:all:16,scoreT:all:8,scoreD:all:6,scoreR:all:5,scoreF:all:3,scoreAP:all:2,scoreTnow:all:3 --slots 8
python -Bu src/launch.py --phase cost --jobs cost:all:45 --slots 5
python -Bu src/analyze31.py
python -Bu src/account31.py
```

独立确认集仅在首次锁定的运行中用于确认。新研究要换未揭盲来源。重放本次设置只用于复现，不能作为新的独立验证。计时按 GPU 上当前驻留数据到实际位置输出，记录启动开销、队列墙钟、训练及确认集的有效样本数，区分单卡吞吐和整批时长。峰值分配、实占与功耗不能替代有效完成时间。抽样性能受共享主机影响，不能直接外推到其他设备。
