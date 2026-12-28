# Physon 的七条并行研究路线

2026-12-27 · 根据项目会话和本机资料整理。FT3、FT7B、FT7C、FT7D 的复算依据与 `phyworldmodel` 的 `v0.4/physon-transformer` 分支提交 `9d0d023` 核对，45 份源文件的 SHA-256 全部一致。本文为选题建议，未登记新实验，未启动训练。

**首选课题是局部施力与动作分叉。** 给模型同一块已有裂纹的板，保存此刻状态，接下来分别继续拉、卸载、轻敲左侧或轻敲右侧。考它能否预测哪边先动、裂纹往哪走、远处何时失去支撑。这个问题能直接检验模型有没有学到动作经过内部结构传递的规律。

如果能并行开展三项，建议另加**断后速度与动能**和**疲劳与软化**。前者可以先在原有物理规则上排查，后者需要独立参考模型。三条线都可以从已验收的 FT2 开始。D 的结构失效指标可以与 A 共用一批分叉轨迹，建议同时记录。

[实验设计与判据](experiments.md) · [本次逐构型统计](evidence.json) · [只读复算脚本](verify_evidence.py) · [三项算例自检](check_examples.py)

## 目标和分工

[项目总纲](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/docs/Physon%E6%80%BB%E7%BA%B2-%E4%BB%A5%E8%A7%82%E5%AF%9F%E8%80%85%E4%B8%BA%E6%A0%B8%E5%BF%83%E7%9A%84%E7%89%A9%E5%85%83%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B.md)希望从有限观测建立物体及其内部连接，给定动作后持续推进，在新证据到来时修正状态。最终应能在同一份三维世界状态上保存、续算、改变动作、比较多个未来，并把有限算力用在最影响结果的区域。

正式研究主干 [FT2](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/docs/FT-status.md) 在二维 40×40 网格上用 Transformer 处理时间、局部区域、物元邻域与物理键。几何、成对传力、外力、阻尼、积分和断键提交有明确的物理规则。预测断键在本子步结束时提交，自下一子步起不再传力。后续学习模块沿用全 Transformer 的约定，简化物理模型仅作对照。

主会话的 [FT7](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/docs/FT7-protocol.md) 从第 32 帧出发，隐藏连续损伤，在第 36、40、44、48 帧接收稀疏带噪观测，最后 16 帧自主推进。X 表示新观测只有位置，XB 还提供部分连接。两组起点都已有精确位置历史和已断连接。**X 也不是从普通视频开始。**

- [FT7B](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/docs/FT7B-protocol.md) 分别检验刚度混合、风险更新与漏断判断。在 FT2 上，保留风险与漏断更新、取消刚度均值插值，末帧位置误差比原混合方案低 4.63% / 4.77%，单位质量动能的绝对误差却高 40.21% / 41.61%。比较采用同一批构型，并按 X、XB 排列。[配对表](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7b/tables/paired.csv)
- [FT7C](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/docs/FT7C-protocol.md) 分开检验逐键历史和同一物体的观测汇总。完整分支 H 相对已有共享汇总的 G，材料综合误差低 0.206% / 0.137%。H 相对有历史但无共享汇总的 T，低 2.323% / 2.332%。四项均过线。运动上，H 比原瞬时模型 I 的末帧位置误差低 1.54% / 1.29%，但 H 对 G 的两项 98.75% 差值区间都跨零。仍不能单独归功于历史。这里是有条件的两组对比，各项收益不能相加。[正式判据](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7c/tables/gates.csv)
- [FT7D](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/docs/FT7D-protocol.md) 确认最终组合 HR。它读最近四次有效测量和同一物体的观测汇总，用它们更新断裂风险与漏断判断，保留物理主干给出的刚度。704 个独立构型中有 512 个主组、64 个低载和 128 个压力样本。HR 通过六项主比较和成本限制，成为缺测研究入口的首选。完整观测仍用 FT2。[判定原表](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7d/tables/summary.json)

**怎样读 FT7D 的改善幅度**　以下三行使用相同的同分布面板、前缀和观测，位置误差都在第 64 帧计算。正号代表误差变大。

| HR 的对照 | X | XB | 可以支持的结论 |
|---|---:|---:|---|
| 固定增益校正 K | −15.95% | −12.08% | 整套学习校正明显有用 |
| 只取瞬时材料证据的 IR | −0.88% | −0.70% | 比较强的同规则材料对照，额外收益较小 |
| 保留共享汇总、只拿掉逐键历史的 GR | +0.19% | +0.22% | 两组都只有 2/8 种子改善，未证明历史的独立运动收益 |

观察融合的选择留给主会话。[FT7D 判据](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7d/tables/gates.csv)中的位置和速度合格，也不代表动能合格。单独与仍做刚度插值的 H 比较，HR 在 X、XB 下的位置误差分别下降 3.76%、4.08%，动能绝对误差分别升高 44.43%、44.10%。这是另一组解释性对照，不能与 K 组混用。[FT7D 配对表](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7d/tables/paired.csv)

**外推限制**　128 个复合压力样本同时增大了材料差异和位置噪声，并把可见率降到 40%。HR 对 IR 的位置误差在 X、XB 下反而高 1.21%、1.40%，不能把原因归到其中任何一项。单次 64 例推演约 1.52 秒，峰值显存为不更新组的 1.992 倍，离 2 倍成本上限很近。[计时与显存](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7d/tables/performance.csv) 研究代码的评分与独立运行包的复现是两个验收项。选题以评分表为依据，A 另设恢复一致性测试。

## 七项怎么选

| 顺序 | 研究问题 | 最小可判别实验 | 失败也能得到什么 |
|---|---|---|---|
| A · 首选 | 改变动作后，远处会怎样运动？ | 同一状态分叉，改变局部施力位置，测未直接受力区的响应和受力路径 | 分清全场伺服、固定弹性图和学习模块各自能解释多少 |
| B · 同期开 | 为什么位置更准，速度却更差？ | 在同一初始状态替换断键时刻、刚度和起点速度，逐子步核算功及动能 | 确定该改事件、受力，还是速度初始化 |
| C · 同期开 | 反复弯折能否改变下一次受力结果？ | 匹配峰值、时长、终点与后续动作，改变循环次数，分开开启软化与疲劳 | 验证数据中的历史是否确实会改变未来 |
| D · 可直接做数据预检 | 猜不中每条键，还能否预报结构失效？ | 在相同观测下生成多个可执行未来，预测失去承载路径的概率和时间 | 分清单键误差、空间相关性和结构风险 |
| E · 三维 | 断开的碎片能否分离、落下、再次碰撞？ | 永久材料键和临时接触分开，先测两块物体和地面，再测断片 | 定位接触检测、冲量、旋转或几何误差 |
| F · 规模 | 能否降低整段推演成本，同时保住裂尖与跨区传力？ | 对比全算、固定刷新、风险刷新与基于真实局部收益的刷新 | 看清可节省的上限，判断调度成本是否值得 |
| G · 视觉 | 已知相机时，能否从图像初始化可推演的状态？ | 同一物理后端分别接精确状态、深度估计、双目和单目结果 | 分清视觉提取、初始状态和动力学各自的误差 |

**合流样例**可以选一块有缺口的薄板。双目观察它被夹持，改变加载位置，预测裂纹贯穿概率、两片分离时间、落地反弹和最后停靠位置。把同一状态保存后换动作再算一遍。对照先用仿真轨迹，之后再用独立实拍验证。每个子任务都有独立读数，避免只凭最终画面决定是否成功。

## 支持选题的三条证据

### 1　早起点的速度问题覆盖了多数构型

我对 [FT3](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/docs/FT3-results.md) 同分布的 512 个构型重新配对。每个构型先对 16 个种子求平均，再比较同一 FT2 权重下“实际断键”和“只记录断键”的第 64 帧误差。两个起点复用了这些构型。

| 起点 | 位置和速度都更准 | 位置更准、速度更差 | 位置更差、速度更准 | 两者都更差 |
|---|---:|---:|---:|---:|
| 第 19 帧 | 87 | **310** | 14 | 101 |
| 第 32 帧 | **425** | 87 | 0 | 0 |

第 19 帧起算，397 个位置改善的构型里有 310 个速度变差，占 78.1%。从第 32 帧起算，512 个构型位置全改善，425 个速度也改善。两个起点的预测长度和观测量同时变化，不能据此确定是哪一项导致差异。B 线会增加等长窗口，并干预受力与事件。

这个计数只看方向，部分差异很小。再以每个构型的只记录组均值为分母，要求位置误差降幅和速度误差增幅**都超过 2%**，两个起点还分别有 **114 和 59 例**。若都要超过 5%，只剩 12 和 25 例。建议同时报告发生频次与幅度，不能把每一次符号变化都视为严重退化。

[原始早起点回写](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_confirm/tables/error_ft19.csv) · [早起点只记录](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_confirm/tables/error_ft_record19.csv) · [晚起点回写](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_confirm/tables/error_ft32.csv) · [晚起点只记录](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_confirm/tables/error_ft_record32.csv)

### 2　已有损伤读数很有用，但当前参考规则几乎不给疲劳留下发挥空间

[参考模型](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/tools/physon_amd/v3_p32/teacher32.py)中，存活键的力幅值是刚度乘伸长率。损伤不会逐渐降低该键的刚度。设临界伸长率为 c，当前伸长率为 s，存活键从零损伤开始，每个子步增加 0.075 × max(s − 0.55c, 0)。只要从未越过临界值，每步最多增加 0.075 × 0.45c。

[参数范围](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/tools/physon_amd/v3_p32x/datax.py)给出 c ≤ 0.095 × 0.85 × (1 + 异质性幅度)。在 256 个子步内，±25% 的累计损伤上界为 **0.8721**，±35% 的上界为 **0.941868**，均小于断裂门槛 1。[FT3 生成检查](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/tools/physon_amd/v4_confirm/holdout4.py)也核对了这一条件。

因此在这段参考仿真内，除初始切口外，新增断键需要伸长率越过临界值。损伤变化可以帮助反推临界值，单靠循环累积损伤却不能在始终不越限的情况下造成断裂。这只约束指定参数、时长下的参考生成器，不约束网络自己的提交结果、其他材料或更长轨迹。

### 3　漏断问题无法只靠纠正过早断键解决

[FT7C 独立面板](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7c/tables/metrics.csv)的主组有 256 个构型，[FT7D 独立面板](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7d/tables/metrics.csv)另有 512 个。两批都用 8 个配对种子。统计对象是真实第 48 帧末仍完好、此后至第 64 帧新断开的键。先在每个种子上汇总命中、误报和漏报，再平均各个种子的召回率及 F1。两次面板只对照现象能否复现。

| 阶段与观测 | 平均真实新断键 | 平均命中 | 平均漏断 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|
| FT7C H · 位置 X | 782.20 | 105.01 | 677.20 | 13.42% | 0.2079 |
| FT7C H · 位置和局部连接 XB | 782.20 | 115.59 | 666.62 | 14.78% | 0.2259 |
| FT7D HR · 位置 X | 767.22 | 111.71 | 655.51 | 14.56% | 0.2241 |
| FT7D HR · 位置和局部连接 XB | 767.22 | 124.13 | 643.10 | 16.18% | 0.2450 |

[评分代码](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/tools/physon_amd/v4_observer/metrics7.py)单列了模型提前切断、但真实第 48 帧末仍存活的键。这些键中，有的后来真的断了，有的直到第 64 帧都没断。后者恰好是全程误报数减去停观测后的误报数。于是可以从逐例表精确分解漏断。

以 [FT7D 的 XB_HR](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7d/tables/cells_FT2_XB_HR.csv) 为例，每个构型平均提前切断 59.86 条，其中 49.35 条是到终点仍未真实断开的误报。按未舍入数计算，643.10 条漏断中，只有 10.52 条被预测得过早，另有 **632.58 条到终点仍未被预测为断开，占漏断的 98.36%**。FT7C 同条件算得 98.13%。这是全部漏断中的比例，分母不包括预测正确的键，也不等于可通过训练消除的误差。

在 FT7D 的 XB_HR 组中，双轴加载占构型的 25%，贡献了 47.95% 的漏断，也贡献了 47.57% 的真实新断键。双轴召回率为 15.51%，整体为 16.18%。因此可把它当作密集断裂压力测试，按加载方向同时报告数量和比率。[加载分组](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/results/amd_v04_ft7d/tables/loads.csv)

[旧版同观测配对](https://github.com/fxilflabur/phyworldmodel/blob/f6477afa20a2bf457846b1f834836a91f7d0b871/docs/P32Y-acceptance.md)也提供了可辨识性证据。在第 32 帧只看运动和连接时，256 对可见历史相同的构型，未来断键集合全部不同。这解释了为何需要 D 线同时考查未来的不确定性与结构后果。它没有给出 FT7C 的精度上限。

## 复核和边界

在工作区根目录执行 `python -B -X utf8 research/physon-parallel-20261227/verify_evidence.py`。脚本只用 Python 标准库，按构型与种子对齐，核对 45 份源文件的摘要、同分布组逐例表、公布均值、事件恒等式和 FT7C、FT7D 各八项比较的点估计。压力组和置信区间引用原表，脚本没有重新执行其重采样。

另可执行 `python -B -X utf8 research/physon-parallel-20261227/check_examples.py`。本次已用有理数精确核对三组自拟算例。A 的七点链逐步响应，切断第 3、4 点之间的键后，后四点始终不响应。B 的 27 组速度与力组合逐项满足动能恒等式。C 的 4 种加载分辨率共 16 组检查全部符合预期。这只验证了试题和计算口径，未运行新模型。

以上分组、计数和漏断下界为**事后探索**。新实验须使用新来源确认。各阶段的测试样本、起点、观测条件不同，不能跨表拼成相对提升。所有新门槛和样本数均为讨论建议。没有改动原仓库、重跑原实验、申请显卡或同步 Git。
