# FT26 · 复算、运行和资源记录

[结论](FT26-results.md) · [登记](FT26-protocol.md) · [独立复核](FT26R-protocol.md) · [逐任务计算记录](../results/amd_v04_uncertainty26/compute.json) · [训练曲线](../results/amd_v04_uncertainty26/training.json) · [校准表](../results/amd_v04_uncertainty26/rule.json)

## 本地复算

在工作树根目录使用 Python 与 NumPy。已用 Python 3.11 和 NumPy 2.4.6 验证。

~~~powershell
python -B -X utf8 tools/physon_amd/v4_uncertainty26/verify26.py
~~~

独立程序只读取公开源码、研究锁、收据和 8 张按家族及种子组织的统计表。它从每个试件的分支计数、力积分、折损和平方误差矩阵重建概率、主选与复核选择，重新计算 50,000 次配对区间和门槛。若四条未来事件指示的误差为 e，表中记录各边求和后的 e eᵀ，混合概率的误差分子为 wᵀ G w。独立程序同时用命中及误报、漏报计数交叉校验对角线。该计算能复核统计，不能从聚合值复原逐键真值或重新认证传感器。

## 私有运行包

解压 `FT26-offline.zip`，进入 `FT26-offline`。需要 Python、NumPy 与 PyTorch。程序只用 CPU，输出路径须尚未存在。包内有 848 项摘要，父运行包和两轮各 8 个 Transformer 权重、公开图像、非盲测的四例多分支状态均在其中。

~~~powershell
python -I -B code/portable26.py --task check
python -I -B code/portable26.py --task resume --out free.npz
python -I -B code/portable26.py --task resume --action pulse --out pulse.npz
python -I -B code/portable26.py --task save --out new80.npz
python -I -B code/portable26.py --task resume --input new80.npz --branch H2 --out sparse.npz
~~~

`save` 从公开几何、初始运动和传感器像素生成第 80 步状态，`resume` 默认使用随包保存的展示状态。选择参数为 `decision`、`map`、`H0` 到 `H3`。默认施力规则为 FT26R。四个分支的概率保留逆温度 4，不用 512 的分数表示置信度。位置从步 80 至 160 每 4 步一帧，力和支撑折扣保留步 97–160 的每个子步。预测中不使用演示的参考结果。

- 同设备、相同批量的独立进程在 8 个先导试件、4 个分支、15 个输出上逐值一致。篡改坐标被拒绝。H0 与冻结 FT23R 的运动、首断、力及预算逐值一致，另有 17 个共同计分字段和逐键 Brier 对照。[复查记录](../results/amd_v04_uncertainty26/checks.json)
- 跨设备首次恢复时，初始置信度求和次序令 4 例的派生预算上限最大相差 9.54×10⁻⁷，触发原逐值断言。封存实验代码不变。便携入口先校验两层状态摘要和模型，再按 CPU 重算此单一派生量。超过 4 倍 FP32 机器精度乘 `max(1, |预算|)` 则拒绝，差量存入 `derived_cap_delta`。
- 在 PyTorch 2.11.0 上，以 CPU 直接恢复展示存档后，两种未来都选择 H3、H0、H1、H1，全部首断时间与云端一致，坐标最大绝对差 2.45×10⁻⁶ 以内。若从像素重新反演，所选分支仍相同，试件 69 有两条连接各提前一步，125→124 和 113→112，坐标最大差约 0.00254。CPU 上重复从同一像素保存所得 143 个字段逐值相同。这些示例不承诺跨硬件或批量逐位复现。

`FT26-lab.html` 内嵌 `FT26-examples.npz` 的三维轨迹、断裂和实际传力统计，不依赖网络。样本来自独立 `show` 空间，同一个 128 试件批次中按揭示切换收益、错误、加载差异和错传的目的选取 41、56、69、95 号。它们用于展示，不代表均值。`FT26-private-evidence.zip` 另存每阶段源码、私有权重、运行收据、按批计分和示例。该包不含训练缓存和完整正式真值。

## 研究复现顺序

云端隔离目录中使用 `lease26.sh` 调用项目 Python，设置 `RUN26`、`GPU_LOCK_DIR`、`PY26` 以及只读父包 `PARENT26`。归档 v01–v07 是互不覆盖的阶段目录。v06 目录只容许锁中列出的源文件与清单。每个队列按长任务优先动态领取，全部收据和权重通过摘要后方可运行正式面板。

1. 父包核验后，v01 执行 `prepare26.py pilot` 和 `prepare26.py collect 64`。v02 依次执行 `fit26.py bench`、`fit26.py train`。v03 进行 `prepare26.py collect2 64`、`fit26.py bench2`、`fit26.py train2`。第二次拟合沿用相同架构和已核验批量，bench2 只封存输入。
2. v04 的 `smoke26.py pilot` 对照父推演，`smoke26.py cold smokeA` 跨进程检查。v05 的 `tune26.py gather` 整理独立校准，`tune26.py choose` 在 CPU 选择。
3. v06 先用 `check26.py` 验证新几何、缺测、错配和分叉，然后运行 `seal26.py freeze`。正式入口 `run26.py <联合锁摘要>` 校验权重和源码后才能生成指定面板。研究锁为 `cee57da80188b66f7daa0aed617ea1866f70e284cce50f511379108231ffb80c`。独立重做应使用新目录与自己的锁，不能重用正式检验资格。
4. v07 的 `demo26.py <联合锁摘要>` 输出独立示例。统计发布、运行包生成、离线查看器生成分别见 `publish26.py`、`package26.py`、`visual26.py`。结果目录只发布聚合计分，不含模型、原始盲测标签或主机信息。

## 资源与物理核算

单卡试跑数据准备在预热后每 128 试件约 2.10 秒，约 61 试件/秒。用同一批 3,072 个训练样本对比普通执行和 CUDA Graph，在 32、64、128 三个批量下，同批量损失轨迹逐值一致。使用批量 128 的 Graph，预热后 14,404 试件/秒，训练峰值分配 1,194 MiB。实际每轮 4,096 训练试件与 1,024 开发试件，两个反演阶段共 16 次独立拟合，每次 32 个 epoch、208,459 个参数。反向用 BF16 混合精度，前向物理和最终预测用 FP32，累加沿用父物理的高精度账目。

20 个任务总计 1,373.18 GPU 秒，2,725 个资源采样，峰值设备显存 8,707 MiB。正式双卡的墙钟 351.13 秒，合计 692.21 GPU 秒。736 个独立家族，包含同状态动作和同试件错配对照后得到 16,896 份种子、试件、条件计分，每份含 5 条真实物理推演，共 84,480 条续推。按成套计分为 48.12 份/秒和 87,872 份/GPU 小时。两条动作和多种子不能增加独立家族数。最大物理残差 8.67×10⁻⁷，支撑预算最大正超额 2.39×10⁻⁷，断后传力、复活、接触与非有限值检查均通过。该预算按预测风险设置，不能保证真实支撑不受损。
