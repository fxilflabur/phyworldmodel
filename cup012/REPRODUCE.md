# 如何复核与真正从第 64 步续算

## 只看与只读核验

下载 Cup-Lab.html 即可离线查看。杯沿和杯把标色，钢球以金、蓝区分先后。页面读取保留的数值和渲染，不在浏览器里再运行物理引擎。点击下载得到的状态包与 results/Cup-S1.zip 相同。

在 cup012 目录使用 Python 3 与 NumPy 执行下列命令。此检查不访问网络或 GPU。验证文件清单、每帧摘要、存档内数组、网页中每条轨迹的断键时间与计数、五组恢复和五组重放。页面数字来自原始轨迹。旋转图用 0.1 mm 坐标量化，验收用未量化的数组。

```sh
python -B verify.py
```

如有 Node、Playwright Core 和 Chrome，可执行 `node test.cjs /path/to/empty-ui-checks`。需使 playwright-core 可用，或设置 PLAYWRIGHT_CORE 指向安装目录。实际测试使用网络关闭的上下文，检查全部 WebP 帧、17 个关键显示条件、旋转、存档下载和 320 / 390 / 768 / 1100 宽度。

## 直接续算的最小输入

- 脱离历史轨迹的显式状态在 results/Cup-S1.zip 内的 input/S1.npz。另一份 Bullet-S1-approx.npz 仅用于复核未通过的刚体冷启动。
- 固定上游 [fd07196](https://gitee.com/hubinix/phyworldmodel/commit/fd07196c03d8d62f63789df381642cbd9af4fc61) 所在的 Git 仓库，含 weights/impact_t1_v3/qkv_s1.pt 和 upstream.json 列出的六个推演文件。程序以 Git 对象读取文件，无需切换目标仓库的当前分支。检查 SHA-256 后才使用冻结权重。
- 复测环境为 Linux、项目 Python 3.10、PyTorch 2.14.1+cu130、RTX 5090。运行时先检查占用、预约与空闲情况，拿项目 GPU 锁并复查后只绑定一张可用卡。使用与其他实验不重叠的输出目录。此脚本不在本机自动安装依赖。

```sh
python -B resume_saved.py /path/to/SE-objects /path/to/new-cup-s1-run
```

运行器创建工作目录，解出显式存档，单独启动 explicit.py。五个方案来自 restart.json。所需的物理数据只有 S1，状态包含 374 个点和两球的位置速度、前次观测位置、损伤、首次失效时间、连接、静长、质量和尺度、接触标记、地面及碰撞冲量。球形后端没有单独的刚体姿态。第二球在第 64 步之后布置，发射轨道只用当时杯体计算。输出 data/restart/after.npz，并对照每分支数值摘要。不同硬件、依赖或批量不保证位级相同，若失败要保留新结果。原始隔离验收入口为 isolated.py，在比较前不读取连续版本的输出。

## 复现实验顺序

以下为完整过程索引。云端副本保留了原始初态和上游输入。环境脚本为本轮私有集群配套，使用另一集群时在新目录中准备合适的路径与独占锁，不能复用现有运行输出。

1. vendor.py 从上游固定提交导出最小源码到 vendor。复核上游来源和形状，按 env.sh 约定检查权重、初态和项目 lease.py 的摘要。实际调度使用 /opt/explorations/venv/bin/python 和 /opt/explorations/logs/gpu-{编号}.lock。预检及锁后均检查 GPU UUID、进程、预约、显存和忙碌率。
2. 原版由 run_full_model_pipeline.py 在只读 G0_init.npz 上运行。参数为 --thr 0.4 --win 2 --max-frac-tick 0.03 --v-hit 2 --family brittle --steps-total 110，结果写到 data/se。连接数 2,346，3% 约 70 条每决策步。该比例从原始轨迹推断并复现，区别于上游脚本默认 2%。基线逐项摘要见 results/verification.json。
3. 对 pilot、topology、ground、single、double、replay 依次使用 `python run_bl.py 批次名 批次名.json`。最终版新增冷启动判断与时刻检查，不改之前面板的物理动作。首轮封存代码见 351f08d。运动学控制记录的是给定速度，计划接触时刻与实际到达时刻应分别核对。
4. `python save_bl.py double data/S1.npz` 取两次位置与旋转快照、活键损伤、原始初态和接触记录。用 `python run_bl.py restore cold.json` 执行刚体恢复。先建立原弹簧几何，以运动学过渡近似交还线角速度。S1 的上一帧只供速度估计，不重演完整前段。原始 cold 作业是启动时刻不匹配的失败记录，正式数值来自 restore。
5. 显式求解器使用 CUBLAS_WORKSPACE_CONFIG=:4096:8。运行 `python explicit.py live gpu.json` 和 `python explicit.py singleLive one.json`，将 live/S1_0.npz 按摘要放到 input/S1.npz。再用 `python explicit.py 任务名 任务名.json` 运行 restart、reset、reverse、forget、oneRestart。fine 另传第三参数 24。时序恢复以固定 12 次内部积分为主。gpuDev 使用了未通过第二球重叠检查的早期放置方案，失败保留在私有归档。
6. render.py 由 Blender 后台在已锁定的 OPTIX 卡上运行，动态领取 renders.json 的帧区间。只给标准镜头的非重复帧分配渲染任务。wide 单独替换原版撞击的广角取景。视频时钟为 24 FPS，按离散示例慢放并停帧，不额外合成断裂事件。

## 完整归档复核

私有数值包的 measurements.zip、frames.zip、more.zip 和 wide.zip 解压到同一个新目录 R，再放入 baseline-check.json。补充包仅增加新的记录或与先前设备回执一致的副本。下列命令在独立工作副本中使用，结果会写入当前脚本所在的 cup012/results。仅运行离线摘要检查无需这些文件。

```sh
python -B audit.py R new-audit
python -B proof.py R
python -B pack.py R encode
python -B build.py /path/to/web/web.json
python -B movie.py R/frames
```

其中 web 与 R 为同级目录。视频需要 FFmpeg、Pillow 与中文字体，可通过 CUP_REG、CUP_BOLD 指定字体。完整重建的 ZIP 时戳和视频编码字节可能随环境不同。直接核验以原始交付 SHA256SUMS 和未量化的数值字段为准。
