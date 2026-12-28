# Physon 物理世界模型 · 研究进展与演示

2026 年 12 月 28 日归档　[下载整份归档 ZIP](https://github.com/fxilflabur/phyworldmodel/archive/refs/heads/archive/physon-progress-20261228.zip)　[阅读 40 页场景图谱](docs/Physon-Guide.pdf)　[上游最新补充](docs/Update.md)

**一块材料受力后，能否从它的表面推测内部，保存已经产生的损伤，再换个动作继续算？** 这份归档从六个仿真场景讲起，记录每次为什么换方案、哪些办法没有通过，以及目前的证据能支持什么结论。

![四段演示的关键画面](research/physon-demos-20261228/validation/video-proof.png)

## 从这里开始

| 想了解的内容 | 文件 |
| --- | --- |
| 看六个场景、两张研究路线图与取舍 | [场景导读版 PDF · 40 页](docs/Physon-Guide.pdf) |
| 快速看四组实验和碎杯对照 | [32 秒演示 · H.264](research/physon-demos-20261228/Physon-32s.mp4) |
| 换动作、开关相机校正、观察漏断、选动作 | [交互物理实验室](research/physon-demos-20261228/Physon-Lab.html) |
| 同一受载状态分别剪切、斜撞和弯曲 | [第 44 步分叉演示](research/physon-demos-20261228/validation/inline-preview.html) |
| 查看双方做过的试验与代码依据 | [Gitee 与个人研究线对比](research/physon-demos-20261228/README.md) · [后续模型驱动视频](docs/Update.md) |
| 追踪选型过程 | [七条候选路线](research/physon-parallel-20261227/README.md) · [SE 对照](research/physon-v04-se-20261227/README.md) · [合流备忘](research/physon-ft17-joint-20261227/README.md) |
| 回查历史版本 | [初版图谱 · 32 页](history/Physon-Review-32p.pdf) · [五轮独立分支的原始验收](docs/Experiments.md) |

GitHub 会显示 HTML 源码。下载 ZIP 后解压，直接用 Chrome 或 Edge 打开相应的 HTML 文件。两项可交互演示均包含所需样本，不需要外网或 GPU。回放在已经算过的方案之间切换，不能给新图片在线推演。

## 主要结论

- **可以跨动作重用部分内部状态。** 在三维联合试验中，换到新几何、内部结构和观测条件后，末位置误差比固定先验低 34.17%。内部连接仍可能错判。
- **运动更准和行动更好需要分别验证。** 第 44 步可恢复继续推演。在陌生条件下，收到第 80 步反馈后重选，比提前选定后段多付 1.41% 的任务成本。
- **两条路线提供互补证据。** 上游已报告将估计的单帧初态接入模型，再用模型轨迹驱动 H3 的碎杯样片。交互页和短片保留较早的首版 M4 三路对照。两次演示的运动来源不同，详见[版本补充](docs/Update.md)。

## 研究快照

| 研究线 | 内容 | 固定提交 |
| --- | --- | --- |
| 主线 | 物元动力学、连续观察、内部反演和支撑保护 | [f6477af](https://github.com/fxilflabur/phyworldmodel/tree/f6477afa20a2bf457846b1f834836a91f7d0b871) |
| A | 动作规划、联合决策与续算 | [f2939a1](https://github.com/fxilflabur/phyworldmodel/tree/f2939a10da1d57c3cba2d3919448f5456e5f7adc) |
| B | 断裂事件与运动误差归因 | [3ad5731](https://github.com/fxilflabur/phyworldmodel/tree/3ad573114a42d7504e8f8f6fc1df927d78a37f99) |
| C | 疲劳、材料规律与隐藏强度 | [0a215d1](https://github.com/fxilflabur/phyworldmodel/tree/0a215d1ab6c7e55f37225fadfaa9d2f8b62dea1a) |

## 归档范围与核验

两版 PDF 的正文和统计口径按原报告保留，末尾索引改成可公开访问的研究文件链接。以场景导读版为阅读入口。文档中的试验为受控仿真，图中算例和整批结果分别标注。本分支独立存放资料，不替换各实验分支。

[文件校验清单](SHA256SUMS) · [样例和数值核对](research/physon-demos-20261228/validation/audit.json) · [离线交互检查](research/physon-demos-20261228/validation/test.json)

演示生成代码按原工作区布局引用归档的只读试件、运行示例和 Git 历史。完整训练数据、未公开的测试材料、模型权重及本地会话均不随本分支发布。旧研究备忘中提到的其他仓库资料按原研究范围另存。

碎杯参考与生成片段来自 [hubinix/phyworldmodel 的首版 M4 演示](https://gitee.com/hubinix/phyworldmodel/tree/dd929060b0825179db19abbda90e95e3e8be8d9b/docs/assets/impact_m1)。完整材料和相应权利归原作者。

