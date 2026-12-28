# 补充进展 · 从估计初态到模型驱动的碎杯视频

本页补充[归档对比报告](../research/physon-demos-20261228/README.md)之后的两个上游提交。两组视频可以并存，展示的是不同验证阶段。

| 阶段 | 参考运动从哪里来 | 可以支持的结论 |
| --- | --- | --- |
| 首版 M4，归档演示采用这组 | 独立物理仿真的参考轨迹 | H3 能用运动和外观参考生成陶瓷碎片的画面，可以和只给首帧比较。 |
| 新版端到端样片 | 标定渲染图估计初态、知识库给材料先验，QKV 决定断裂，Blender Bullet 推进，再把模型运动交给 H3 | 上游已报告单条模型驱动链路可运行。先前八场已知物性的闭环得分不能直接移作这条链路的成绩。 |

## 新提交改变了什么

[597273f](https://gitee.com/hubinix/phyworldmodel/commit/597273f) 对齐单帧初始化与训练阶段的连接拓扑，按置信度限制每个时刻新增断键的数量，并从预测轨迹确定静态取景。[驱动程序](https://gitee.com/hubinix/phyworldmodel/blob/fd07196c03d8d62f63789df381642cbd9af4fc61/tools/physon_impact/run_full_model_pipeline.py)的单步比例上限默认值为 0.02。

[fd07196](https://gitee.com/hubinix/phyworldmodel/commit/fd07196c03d8d62f63789df381642cbd9af4fc61) 报告完成 376 个节点、56 帧的杯体运动推演，渲染成 5 秒参考，再生成 1024×768、124 帧的成片。按该报告，本次没有以真值运动替代模型运动。

[原始报告](https://gitee.com/hubinix/phyworldmodel/blob/fd07196c03d8d62f63789df381642cbd9af4fc61/docs/Physon-AMD端到端全模型驱动链路验证报告.md) · [模型运动参考](https://gitee.com/hubinix/phyworldmodel/blob/fd07196c03d8d62f63789df381642cbd9af4fc61/docs/assets/impact_m1/model_driven_ref_h264.mp4) · [H3 成片](https://gitee.com/hubinix/phyworldmodel/blob/fd07196c03d8d62f63789df381642cbd9af4fc61/docs/assets/impact_m1/h3_model_driven_r2va.mp4) · [并排视频](https://gitee.com/hubinix/phyworldmodel/blob/fd07196c03d8d62f63789df381642cbd9af4fc61/docs/assets/impact_m1/compare_h3_model_driven_vs_physon.mp4)

## 仍要分开的三个问题

1. 材料族按脆性给定，材料参数依赖知识库。相机标定已知，来球速度 2.0 米每秒由外部指定。未验证只看未知物体照片就能恢复全部物性。
2. 样片的画面构图与模型运动的广角取景不同。观察“先撞后碎”有价值，碎片轨迹与落点是否准确仍需匹配机位后独立测量。
3. 这份补充根据公开提交中的实现与验收报告整理，没有重新调用视频生成服务，也没有在同一场景重跑两套系统。个人研究线的状态复用、主动探测与控制仍按原来各自的判据报告。

