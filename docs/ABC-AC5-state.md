# 从受载的第 44 步继续计算

[联合验收](ABC-AC5-results.md) · [交接程序](../tools/physon_amd/abc_ac5/continue44.py) · [本次输出](../results/abc_ac5_delivery/consumer/result.json) · [只读核验](../tools/physon_amd/abc_ac5/check_continuation.py) · [上一份交接记录](../results/abc_ac5/records/j-bridge/bridge_101.json)

## 两个边界

本示例为种子 101 的八份 6 × 5 × 5 三维试件。原生主线支持从 FT19 初态分叉。A5 × C5 扩展了已经受载后的恢复。两份状态都以同一套编号解释靶体、撞击体和连接。由 C5 的 [无标签状态导出程序](https://github.com/fxilflabur/phyworldmodel/blob/0a215d1ab6c7e55f37225fadfaa9d2f8b62dea1a/tools/physon_amd/abc_c5/export_state.py) 从 C5 实验包导出，联合归档中也保留完整的 world44.npz。内部场是估计量，两套强度是备选假设。公开初态、已测证据和后验可用，真实弱强标签与参考未来均未随状态转交。

|文件|可用入口|用途|SHA-256|
|---|---|---|---|
|ft19-initial.npz|封存版 Transfer.fork|共同几何、公开速度、内部材料、缺键概率与解码图、观测覆盖|014e91640f3652c1d30b7b323b8449b7e76527dd0f5827a4123dc86fb1fb43c2|
|world44.npz|本分支 continue44.py|原生初态加弱、强两套连续状态，含位置速度、拓扑、首断、时序记忆、功和冲量，另有后验与已测特征|d6febe667d36d7db2ba334d66f9716a0fb792ae8bc8c2cdfd797fa181b002f47|

原生初态的 step 为 0，evidence_through 为 96。后者属于前置可复位试探的测量时间轴。正式连续受载从另一条时间轴的 0 开始，弱强两套延续均停在 44，不能把试探的第 96 步当成正式动作的未来观测。

## 最小执行

只使用可信、验过摘要的示例。入口仅接受上表的固定样例，禁止直接将来历不明的 PyTorch 存档或 Python 路径用于加载。准备已解压的原版 physon-transfer 目录，须与本分支 [封存协议](ABC-AC5-protocol.md) 的发行包一致。新进程无需前置相机包、试件生成器、原始控制轨迹、A5 排序权重或 C5 读出权重。此时后验已在文件里，FT10 负责前推。

在依照项目约定取得一张空闲 GPU 的独占锁并复核、绑定后，从本分支根运行以下命令。把路径指向独立的副本，输出文件必须尚不存在。脚本与同目录的 world.py、branches.py、trial.py 一同使用。

```bash
python -B tools/physon_amd/abc_ac5/continue44.py \
  --release /path/to/physon-transfer \
  --state /path/to/world44.npz \
  --out /path/to/new-result.json
```

默认每份内部假设分别执行剪切后追加、斜撞后自然延续、弯曲后制动。也可加 `--action shear --then augment` 选择一条程序。六个首动作和三种续段名称见 `--help`。该工具处理指定控制下的物理前推。需要目标条件的决策时，恢复 A5 和 C5 的模型与校准，见 [复验说明](ABC-A5-reproduction.md)。

程序首先核对完整文件和内嵌初态摘要，复核冻结发行版、种子、节点和键顺序，用当前网格与原 FT10 重新绑定状态。对每个假设只读恢复一次，按控制复制，推进至 80、96、160，检查不可逆断裂与剩余误差。此流程没有调用 start 或 infer，不重放 0 到 44。输出中每条分支的 per_case 为 8 × 15 个物理量，依次为五个位置投影、五个速度投影、靶体新增断裂比例、平均动能、冲量、靶体新增断裂数和功，详见 [response](../tools/physon_amd/abc_ac5/branches.py)。第 12、13、15 列以靶体节点数归一。

## 交付复核

独立进程只使用指定状态和原版物理包。48 条续算在第 160 步完成。每组 15 个响应均值，合计 90 个数，与配对交接测试的记录逐值相同。另核对所有组的历次断键统计，最大控制残差约 1.01×10⁻⁷。此处核对的是逐组均值和断裂总数，不能据此声称每帧每个节点逐位一致。

|假设|首段与续段|44 步时全体断裂|此后全体新增断裂|160 步累计靶体断裂|
|---|---|---:|---:|---:|
|弱|剪切后追加|29|1|30|
|弱|斜撞后延续|29|430|451|
|弱|弯曲后制动|29|77|106|
|强|剪切后追加|7|0|7|
|强|斜撞后延续|7|42|40|
|强|弯曲后制动|7|5|12|

每行按 8 份试件合计。斜撞中有撞击体自身断裂，弱端 8 条、强端 9 条。复核时曾把全体断裂总数与靶体计数直接比较，现分别与旧交接记录核对，并按原始边表核对首份弱端示例。目标成本只计靶体，实验代码与裁决未改变。

该工程检查额外使用 [一张卡 16.7325 秒](../results/abc_ac5_delivery/consumer/state/j-coldstart/release.json)，前推 2.858 秒，整个进程冷启动与释放另计。持久包为 `/mnt/sfs_turbo/explorations/projects/physon-abc5-j-20261227/backup/lab-ready.tgz`，SHA-256 为 `a19880e3421330d73322da3d60427fd69ca925a8c00b86fa1fa7927da0ddb562`。无需 GPU 的复核如下，可省略 --archive 和路径，仅核对 Git 内证据。

```powershell
python -B -X utf8 tools/physon_amd/abc_ac5/check_continuation.py --archive D:/explorations/archives/physon-abc5-20261227/a/extra/lab-ready.tgz
```
