# P3.3R 复验记录与命令

[预注册](PROTOCOL-v0.3-P33R.md) · [验收](P33R-acceptance.md) · [执行程序](../tools/physon_amd/v3_p33r/) · [校验清单](../results/amd_v03_p33r/SHA256SUMS)

## 离线检查

在仓库根目录运行，不需原模型、网络或 GPU。Python 与 NumPy 支持统计核验，合成接口测试另需 PyTorch 和 SciPy。

```sh
python -B -X utf8 tools/physon_amd/v3_p33r/verifyr.py
python -B -X utf8 tools/physon_amd/v3_p33r/test_r.py
python -B -X utf8 tools/physon_amd/v3_p33r/reportr.py --check
```

校验输入的版本摘要与训练来源。逐组重算 AP、D、刚度、事件、空间头的检查点选择、风险倍率和提交门槛。用按完整构型与模型种子的误差表重算 50,000 次抽样。另直接按抽中索引重复汇总两项末帧位置主检验，以核对计数权重实现。loads_r.py 使用同一份逐构型误差做事后按加载分组的 50,000 次交叉重采样，随机源 2026123434，可用 --check 核对。复核 D 主干、各头和 AP 都有 16 份不同摘要。用浏览器检查 [交互页](P3-replication.html) 时设好 CHROME_BIN 与 playwright-core 的模块路径，执行 `node tools/physon_amd/v3_p33r/verify_reportr.cjs`。

## 云端重做

原运行号 `physon-amd-v03-p33r-20261226`，工作目录位于 `/opt/explorations/runs/` 下，持久目录为 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v03_p33r_20261226`。独立复现使用全新的 W、S，禁止用原目录作输出。Git 不包含大型轨迹、逐键标签和模型权重。以下命令依赖云端留下的 P0、P1、P2、P3.1、P3.2、X、Y、A、B 运行源码和数据。

按照 [P3.2](P32-reproduction.md)、[A](P33A-acceptance.md) 和 [B](P33B-acceptance.md) 的环境和 queue 函数设置，PB、SB 指向 B，PZ、SZ 指向 A，PY_STAGE、SY 指向 Y，PX、SX 指向 X。PYTHONPATH 按本轮、B、A、Y、X、P3.2、P3.1、P2、P1、P0 的各 src 顺序排列。创建空目录 W 下的 src、state、logs、records、history、protocol 及 S 下的 data、models、stats、work。同步本轮 .py 与共享 launch.py、attention.json 和协议，不传本机配置或工作区。

- P2 的 coarse.pt 仅用训练与开发切片，AP 不生成下游已不需要的全量缓存。P3.1 直接载入本种子新训练的 AP，训练时读取原 D 的 608 批和 CUDA 图规则。逐键输入使用 P3.2 的冻结训练特征缓存，以新训练主干重新编码。
- 第 101 号是首张空闲卡的真实基线。原单卡任务完成后再派发 102–116。部署预检只需要 101 的已完成模型，可在后续训练末段使用空闲卡。全部成功后才允许 seal。每次调度前后核对进程、锁、预约和显存，固定 B64 和严格 FP32 评分。
- 新一轮的 AP、D、三个逐键头和四种力修正特征的系数分别保存为每种子的四个文件。跨卡并行的是不同种子，各自始终按真实依赖次序推进。新种子与旧种子无交集，原先五个模型不计入新裁决。

```bash
python -Bu src/inputs_r.py
queue baseline chain:101:175 1
queue train chain:102:172,chain:103:172,chain:104:172,chain:105:172,chain:106:172,chain:107:172,chain:108:172,chain:109:172,chain:110:172,chain:111:172,chain:112:172,chain:113:172,chain:114:172,chain:115:172,chain:116:172 8
queue check checkR:101:26 1
python -Bu src/panelr.py seal
queue new generateR:0:8,generateR:1:8,generateR:2:8,generateR:3:8,generateR:4:8 3
python -Bu src/panelr.py panel
queue score repeat:101:41,repeat:102:41,repeat:103:41,repeat:104:41,repeat:105:41,repeat:106:41,repeat:107:41,repeat:108:41,repeat:109:41,repeat:110:41,repeat:111:41,repeat:112:41,repeat:113:41,repeat:114:41,repeat:115:41,repeat:116:41 8
python -Bu src/panelr.py check
python -Bu src/aggregater.py
python -Bu "$PX/src/budgetx.py"
python -Bu src/check_storage_r.py
```

协议先于新初始化归档在 6019c5b，单链验证和统计实现为 38c41b2，全部训练及独立来源索引归档在 e6a9761。每次执行以对应目录的时间、程序哈希与租用回执为准，跨软件栈或更换批量不承诺逐位相同。
