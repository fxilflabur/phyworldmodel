# FT21–23 · 恢复状态与复算接口

## 一、先确认用途

| 入口 | 需要什么 | 可以验证什么 |
|---|---|---|
| Git 中的验收复算 | Python 3.10+ 与 NumPy | 已登记的代码摘要、每个家族的指标、五份冻结记录、配对区间和原始判定 |
| 离线实验室 | 现代浏览器 | 旋转、播放、对照失效位置及误差。显示来自展示空间的三维轨迹，不含正式测试的未来帧 |
| 模型运行包 | Python、NumPy、PyTorch | 从公共测量恢复状态并推演，逐时隙更新以及断裂风险和材料表预测 |
| 完整本地档案 | 上述工具，视频解码另需 FFmpeg | 栈道原始时序、三步长计算、静置与重启、两种高度及重排、运行包与展示的一致性 |

计算用 Python 3.10.12、PyTorch 2.14.1+cu130、NumPy 2.2.6。统计复算另以 Windows Python 3.11、NumPy 2.4.6 运行。代码断言必须启用。计算使用非语言的物理 Transformer。模型训练和验证没有向 LLM 或 VLM 发送实验数据。材料参数均为合成描述符。

## 二、从 Git 复算

在研究分支根目录执行下列命令。第一条默认不联网，不使用 GPU，不依赖任何模型文件。第二条单独回归上次的 FT18–20 记录。

~~~powershell
python -B -X utf8 tools/physon_amd/v4_analysis23/verify23.py
python -B -X utf8 tools/physon_amd/v4_release20/verify_all20.py
~~~

若本地有完整档案，可再以 `--archive` 指定档案根目录，跳过长视频解码可加 `--no-video`。这些校验会重算统计，检查公开例的轨迹及能量，重建离线实验室并比较内容，校验模型运行包和历史版本。仅 Git 数据不能重新训练全部模型。每个指标文件为 gzip 压缩 CSV，`seed`、`family`、`twin` 三列保留统计层级。事件组的 `none`、`first`、`both`、`late` 四种配对共用同一试件。

## 三、离线模型

建议使用 `physon-ft21-23-integrated.zip`，SHA-256 为 `a06a091eee188d0a2f4868df9ef6afbedfd9df2eaa3f1d7fa32d9c9b44f73707`。它保留基础包的 818 项文件，另含集成推演入口和只带公共探测图像的材料改组样本，共 820 项。详见[材料编号与状态恢复](FT10C-integration.md)。八种子新增 32 项推演和 8 项材料编号往返检查均通过。

也可将基础包 `physon-ft21-23-runtime.zip` 解压到空目录，进入其中的 `physon-continuity` 目录。压缩包 SHA-256 为 `c5d4ecfd26fa5f30b6cebad3d9a1b582077c971495a7ab638dbe900d89957bd8`。有 818 项带摘要文件，296 份权重，其中 240 份来自原运行包、56 份为本轮新增。56 份包括 8 份首版失败事件模型和 8 份窄范围材料对照，不能把它们全当作可部署改进。

默认 CPU 可直接推理。以下命令的输出路径要求尚不存在，复跑时使用新文件名。

~~~powershell
python -I -B portable23.py --check
python -I -B portable23.py --test
python -I -B portable23.py --task save --out saved-at-80.npz
python -I -B portable23.py --task resume --input saved-at-80.npz --out continuation.npz
python -I -B portable23.py --task save-corrected --out updated-at-80.npz
python -I -B portable23.py --task resume --input updated-at-80.npz --out continuation-updated.npz
python -I -B portable23.py --task guarded --out guarded-events.npz
python -I -B portable23.py --task materials --out material-tables.npz
~~~

| 命令参数 | 运行路径和边界 |
|---|---|
| `save`、`save-corrected` | 第 80 步保存运动、材料后验、键状态、本构历史和功账。后者额外读取四次曝光。禁止加载真实内部标签 |
| `resume` | 默认用已保存的 101 号模型示例，也可接收同种子导出的状态。输出第 84 至 160 步、每 4 步的轨迹 |
| `memory`、`corrected` | 前述两个版本从初始观测开始再恢复推演。默认命令的后半段保留相同扭转和复合加载 |
| `events`、`guarded` | 原 FT21、附带相机平移保护的 FT21S。八次交错曝光，随后自动推演。输出 `alarms` 依次为本次报警、属于第二次的报警、当前分数 |
| `protected`、`timing` | 在加长切口上比较 FT19R 与 FT20-V 联合基线及其原时序修正。保留逐键施力和折损 |
| `revised` | 运动校正后从第 96 步再启用受限的时间修正。此路径仅供复查，仍未通过时间验收 |
| `materials` | 给相同材料描述符，输出原、窄范围续训和扩展材料配对表。每个输入有 00、01、11 三种配对，列为轴向刚度、临界应变、接触刚度、接触阻尼、轴向黏性。此命令未自动更换其余任务的原材料权重 |

`inputs/base.npz`、`notch.npz`、`events.npz` 是非计分样本。内含公共静止几何、外部速度、已知材料表、质量、外壳类别、探测图像和后续相机包。内核位置的类别一律为 −1，真实内核与事件时刻不提供给接口。`inputs/state.npz` 是另一个 101 号状态单例，`uninterrupted.npz` 只在自检中读取，不参与 `resume`。命令按输出类型明确隔离。位置、速度或网络摘要改变时拒绝加载。摘要用于内容核对，不能代替来源认证。

在云端独立解压后，用新的 CPU 进程对 101 号执行九个接口，对 102–108 号分别执行八个接口。总计 65 项通过。跨 CPU 与原 GPU 的保存状态续推，坐标分量最大差为 9.54 × 10⁻⁷ 格。不同设备、软件版本与并行量不保证逐值一致。其他用户自有输入只能使用当前模拟相机的标定、画幅和字段约定，尚不能直接读取普通视频。

## 四、运行记录

- [首轮版本](../tools/physon_amd/v4_continuity/study.py) · [运动复核](../tools/physon_amd/v4_recovery23/study_r.py) · [相机复核](../tools/physon_amd/v4_robust21/study_s.py) · [材料覆盖](../tools/physon_amd/v4_coverage23/coverage_c.py) · [隐状态接入](../tools/physon_amd/v4_integration23/bridge.py)
- [计分清单](../results/amd_v04_continuity/lock.json) · [云端缓存和权重摘要](../results/amd_v04_continuity/storage.json) · [GPU 回执](../results/amd_v04_continuity/ledger.json) · [统一校验程序](../tools/physon_amd/v4_analysis23/verify23.py)
- GPU 实验使用项目虚拟环境、全局设备锁和单设备绑定。在本机不要直接运行云端锁脚本。云端实验目录为 `/mnt/sfs_turbo/explorations/projects/physon-ft21-23-20261229`。16 份配对材料权重来自在线生成的描述符。其他训练及校准缓存中登记了 256 个分片，重读 7,637,302,720 字节并核对哈希。保留在云端，未复制到 Git 或离线运行包。
- 原始运行包、复核输入和冻结脚本独立保存。旧版文件没有原地改写。开发过程中出现了短历史对照的空字段、合批的浮点差异、零干预日志长度、CUDA 图中使用主机时间索引、测试几何命名空间、脚本目录和展示模块加载顺序问题。失败记录均保留。统计导入时也修正了 `outside` 字段名与路径导入，不涉及修改预测值或选择样本。
