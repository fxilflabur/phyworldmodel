# Blender 物理与渲染数据管线

## 背景

原计划使用新版 Unreal 在云端 headless 产图，但官方 Linux 预编译包需要 Epic 账户登录，当前浏览器无登录态，GitHub 账号也没有 EpicGames/UnrealEngine 私有源码权限。此前本机 UE 4.21.1 定制版又因 `Azure*` 插件加载崩溃而不可用。

用户提出可改用 Blender 作渲染或物理引擎。经云端实测，Blender 4.5.3 LTS 自带 Bullet 刚体物理并可在后台运行 Cycles 无头渲染，因此采用**Blender Bullet 做物理仿真 + Cycles 做观察渲染**的路线，不需要 Epic 登录，也不再使用 `provisional_analytic` 手写轨迹作为本轮标签。

## 云端环境

- 服务器：`121.36.230.20`
- 系统：Ubuntu 22.04
- Blender：`/root/p1-ayano-b-1224-2148/blender-4.5.3-linux-x64/blender`
- 已补依赖：`libXrender`、GL/EGL 相关库、`python3-pil`、`python3-numpy`、Vulkan/Xvfb 工具（前期环境准备）。
- 云端共享结果目录：`/mnt/sfs_turbo/explorations/projects/unreal/datasets/physon_blender_pilot_v0`

## 物理场景设计

每条场景有两个追踪槽位：

- A：蓝色方块，`rigid_body.kinematic=True`，位置按脚本关键帧驱动，相当于外部施加给 A 的运动输入；
- B：红色球体，主动刚体（`kinematic=False`），质量、摩擦和恢复系数按参数设置，由物理引擎计算响应。

内部连接类型为：

- `free`：不建立 A-B 约束；
- `spring`：建立 `GENERIC_SPRING`，只开启 X 方向弹簧，设置 `spring_stiffness_x` 与 `spring_damping_x`；
- `rigid`：建立 `FIXED` 刚性约束。

约束对象是逻辑对象，**不作为网格绘制**。图像只显示地面网格、A 和 B，以及后期拼图时添加的 A/B 字母、时间和 1 m 比例尺。

物理设置：

- 重力显式设为 0，避免把任务变成普通下落问题；
- 60 fps，仿真到第 96 帧；
- 每帧 20 个子步，30 次求解迭代；
- A 按正弦加缓慢漂移的运动轨迹做位置驱动，B 由 Bullet 响应；
- 在第 1、14、27、40、53、66、79、92 帧导出位置和速度，并用 Cycles 渲染对应 RGB 图。

这是一种受控的物理识别任务：A 是已知驱动槽位，B 的运动是由隐藏连接类型、刚度、阻尼、质量和碰撞共同决定的物理结果。B 的轨迹不由脚本逐帧填写。

## 渲染与拼图

- 渲染器：Cycles，`device=CPU`，每批 Blender 使用固定线程数；
- 正交相机，固定像素与世界尺度映射；
- 每条样本输出 8 张 480×300 的 Cycles 图像，在云端拼成 2×4 观察图；
- 拼图上只添加槽位标识、时间戳和 1 m 比例尺，不添加连接类型文字。

## 图像测量 CV 与真值的关系

- `link_truth` 和 `frames` 中的位置/速度来自 Blender 刚体求值与仿真场景，属于物理后端结果；
- `cv_gaps_m` 由云端对渲染出的图片做颜色分割，得到 A/B 中心像素坐标后换算；
- 如果某帧颜色分割像素数不足，记录 `fallback_frames`，并用相机投影坐标兜底，不把兜底帧伪装成纯 CV 测量。

`manifest.json` 会报告总 `cv_fallback_frames_total`。训练使用有效 CV 间距，同时也会报告其数量。

## 与 Kimi 和验证训练的配合

1. 场景参数沿用首批 `proposals.json` 中的组合，其中 179 条来自 `k3.2-flash` 提案、13 条为程序参数扩展；
2. 物理与图像由 Blender 重新生成，与此前解析数据不混用；
3. Kimi VLM 只看新拼图和追踪任务，输出估计间距、连接类型候选与置信度；
4. 物理标签仍来自 Blender，Kimi 输出不作为正确标签；
5. 使用与首批相同的分类 MLP 和刚度回归代码训练，以便对比观察结果变化。

## 代码

- `tools/physon_data/blender_worker.py`：在 Blender 内执行刚体仿真与 Cycles 渲染；
- `tools/physon_data/blender_postprocess.py`：在云端生成拼图与图像颜色分割测距；
- `tools/physon_data/blender_data.py`：本机编排远端并发 worker、回收数据、调用 Kimi 视觉标注和训练。

## 192 条真实 Blender 数据与训练结果

正式目录：`D:\ai-app\space\out\physon_blender_pilot_v0`。云端原始结果保留在 `/mnt/sfs_turbo/explorations/projects/unreal/datasets/physon_blender_pilot_v0`。

- Blender 物理仿真与 Cycles 渲染：192/192 成功，四个 worker 退出码均为 0；
- Kimi VLM 有效结构化标注：192/192；
- `cv_fallback_frames_total` 为 24（共 1536 帧，约 1.56%，其余帧均由颜色分割测距）；
- VLM 标注累计 211,380 tokens（prompt 176,640、completion 34,740）。

| 方法 | 测试准确率 | Macro F1 |
| --- | ---: | ---: |
| Kimi VLM zero-shot 类型判断 | **66.67%**（32/48） | 0.6512 |
| 用 Kimi 特征训练 MLP（`vlm_full`） | **89.58%**（43/48） | 0.8971 |
| 用程序测距特征训练 MLP（`cv_gaps_only`） | **100%**（48/48） | 1.0000 |

`vlm_full` 混淆矩阵（行是真值，列顺序 free/spring/rigid）：

```text
free   -> [14, 0, 2]
spring -> [1, 15, 0]
rigid  -> [2, 0, 14]
```

### 与解析版数据的对比

此前手写 `provisional_analytic` 数据的对应结果为：Kimi zero-shot 52.08%、Kimi 特征 MLP 52.08%、CV 特征 MLP 95.83%。在 Blender Bullet + Cycles 版本中，三者均提升。

解释上不能简单归因于“模型更喜欢 Blender 画质”，主要原因还包括物理任务结构改变：A 由明确外部轨迹驱动、B 由物理连接响应，free/spring/rigid 的相对运动差异更清楚，而解析版中存在较多自由碰撞与参数重叠。

测距与刚度指标：

- CV 图像测距 MAE：0.00665 m；Kimi 估计间距 MAE：0.18120 m。Kimi 数值仍不如程序测量，但在弹簧与刚性类上的误差比 free 类小；
- 刚度回归：Kimi 特征 `R²=0.0196`（基本无提升），CV 特征 `R²=0.7206`、MAE 5.92 N/m（基线 MAE 13.90）。说明精确刚度仍应交给测量和数值模型，Kimi 更适合类型/语义层证据。

这组结果支持 Physon 分工：物理引擎提供可区分物理过程和真值，VLM/LLM 提供类型与语义候选，CV/程序提供精确运动测量。
