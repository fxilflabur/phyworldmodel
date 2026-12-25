# Unreal 与 Kimi 数据生产及验证训练

## 目标

本工作面向 Physon Observer 的训练数据建设，目标是形成两条可替换的数据生产通道：

1. 物理仿真后端提供状态、连接、事件和隐藏结构真值，未来以 Unreal Physics 为主要来源；
2. Kimi K3.2 Flash 负责场景方案、视觉识别和结构/语义假设，程序的测量与物理仿真负责产生可验证目标。

数据不把 LLM/VLM 输出自动升级为物理真值。训练标签始终来自物理仿真真值；Kimi 观察只作为模型输入特征或零样本基线。

## Kimi 接口配置

当前密钥属于 Kimi Code，调用方式为 OpenAI 兼容接口：

- Base URL：`https://api.kimi.com/coding/v1`
- 模型：`k3.2-flash`
- 推理强度：`low`（场景批量生成和图像识别任务）
- 密钥只从环境变量 `KIMI_API_KEY` 读取，不写入代码、数据或仓库。

接口已通过真实文本与图像请求验证，模型返回可用 JSON。Kimi Code 与开放平台不是同一计费/接入体系，不要把该模型名和密钥直接改为 `api.moonshot.cn`。

## Unreal 环境核查与当前阻塞

本机找到 UE 4.21.1 定制引擎：

`D:\gameres\eow_art_restored\trunk\UE4Engine`

存在 `UE4Editor.exe`、`UE4Editor-Cmd.exe` 和 `PythonScriptPlugin`。实际启动测试发现：

- 不带项目参数运行时返回非零退出码；
- 使用最小 `.uproject` 调用 Python 脚本时，在加载 `AzureCookPlugin`、`AzureGenerator`、`AzureLua` 等定制插件后发生本地段错误；
- 尝试通过 `-disableplugins=` 禁用上述插件，日志仍显示它们被加载，随后再次段错误；
- 远端两台 GPU 服务器未找到现成的 UnrealEditor。

因此当前不能诚实地把首批数据称为“Unreal 物理仿真数据”。为了不让流程停住，首批数据明确标记为 `provisional_analytic`，用于先验证“Kimi 场景生成 + 观察标注 + 小规模训练”闭环，不进入未来 Unreal Gold 数据集。

正式接入 Unreal 的建议是：在干净的官方 UE5/Chaos 环境或独立构建机上实现命令行场景执行器，输出与本管线一致的状态真值和轨迹文件，再替换 `sim_backend.py` 中的后端。不得通过修改旧定制引擎目录来掩盖插件兼容问题。

## 首批验证任务

### 物理与隐藏状态任务

每条场景包含两个有固定追踪槽位的物体：

- `A`：蓝色方块；
- `B`：红色圆。

A/B 之间存在一个**不在图像中绘制出来的内部连接**，三种真值类型为：

- `free`：无内部连接；
- `spring`：弹性连接，刚度在变化范围内采样；
- `rigid`：高刚度近似刚性连接。

每条轨迹持续 1.6 秒，内部积分步长 0.0025 秒，输出 8 帧位置和速度。图像只画 A/B、网格、时间戳和 1 m 比例尺，不画内部连接，也不泄露连接类型文字。

这是隐式结构识别任务：观察者只能根据物体运动判断连接性质，不能靠直接看到连线作答。

### 三类数据来源

1. **场景方案**：`k3.2-flash` 批量提出参数组合，程序校验和限制合法范围；
2. **参数扩展**：对不足配额的模式，由程序在限定物理范围内做参数扩展，样本标记为 `program_parameter_expansion`，不冒充 LLM 原始提案；
3. **观察与标签**：Kimi VLM 只看拼图和追踪任务，输出 8 个估计间距、连接类型候选 `mode_hint`、置信度和简短依据。仿真轨迹是唯一的监督真值。

同时用渲染图中的颜色中心自动测量得到 `cv_gaps_m`，作为不依赖 LLM 的观察特征基线。

## 验证训练设计

只使用 `vlm_observation.valid=true` 的样本。三类连接按类别分层划分为训练、验证和测试集，用验证集选择最佳权重，测试集只评一次。

### 连接类型三分类

比较三组：

- Kimi zero-shot `mode_hint`：不训练，`unknown` 单独统计且不计为正确；
- `vlm_full`：用 Kimi 的间距序列、类型候选和置信度训练小型 MLP；
- `cv_gaps_only`：只用以程序从渲染图测出的间距序列训练小型 MLP，作为观察测量基线。

该对照可以区分：Kimi 是否已经答对、Kimi 特征里是否还有可学习的有效信息、以及程序测量能提供多少信息。

### 弹性连接刚度回归

只在 `spring` 样本中预测真实刚度 `N/m`，分别使用 Kimi 估计间距和 CV 测距训练模型，并与训练集均值基线比较 MAE 和 `R²`。

## 代码与复跑

代码位于 `tools/physon_data/`：

- `kimi_client.py`：Kimi Code HTTP 调用、重试和 JSON 提取；
- `sim_backend.py`：首批 `provisional_analytic` 物理后端；
- `render.py`：观察拼图、比例尺和图像颜色中心测距；
- `generate.py`：场景提案、仿真、图像、视觉标注与断点续跑；
- `train.py`：分类、刚度回归、指标、模型权重和观察对比图；
- `selftest.py`：不调用 API 的基础自测。

运行命令（Windows PowerShell 中设置环境变量）：

```powershell
$env:KIMI_API_KEY = "<your-key>"
$env:PYTHONPATH = "."

python -m tools.physon_data.selftest
python -m tools.physon_data.generate `
  --out D:/ai-app/space/out/physon_kimi_pilot `
  --count 192 `
  --workers 6
python -m tools.physon_data.train `
  --dataset D:/ai-app/space/out/physon_kimi_pilot/dataset.json `
  --out D:/ai-app/space/out/physon_kimi_pilot/training
```

生成器支持断点续跑：`proposals.json` 和 `annotations.json` 已存在时会复用，避免重复购买场景提案或对已完成样本重复调用 VLM。

## 后续接入 Unreal 时的数据要求

Unreal 后端至少要导出：

- 资产与场景版本、相机和物理时间步；
- 物元槽位 ID、位置、速度、关节状态与连接 ID；
- 隐式 PhysLink 的类型、刚度/约束参数、承载阈值与当前损伤（如任务涉及）；
- 接触、断裂、进入区域、制动等事件及连续时间载荷；
- 观察图与真值状态的精确帧时间对应关系。

Kimi 在这些数据上的角色仍是生成场景方案、解释观察、提出隐含结构和异常假设；Unreal 导出的状态才是对应真值。不能把 VLM 对隐藏连接的判断回填为训练标签。

## 首批真实运行结果

### 数据与调用规模

正式数据目录：

`D:\ai-app\space\out\physon_kimi_pilot_v0_b`

- 样本数：192（free、spring、rigid 各 64）；
- Kimi 原始场景提案：179 条（93.2%）；
- 程序参数扩展：13 条（6.8%），单独标记 `program_parameter_expansion`；
- Kimi VLM 返回有效结构化标注：192/192；
- VLM 标注累计用量：约 206,379 tokens（含提示与生成）；
- 额外“CV 测距 → Kimi 文本推理”实验累计用量：6,771 tokens；
- 训练、验证、测试划分：120 / 24 / 48，按连接类型分层；
- `dataset.json` SHA-256：`01546a6669201b84e4f1107a32fb3439e5c2418df2e50f0b18f07adb0e1c370d`。

物理标签来自 `provisional_analytic` 解析仿真，不是 Unreal。所有模型输入中，Kimi 只拿到图像或程序测距结果，没有拿到 `link_truth`。

### 连接类型分类

| 方法 | 测试准确率 | Macro F1 | 说明 |
| --- | ---: | ---: | --- |
| Kimi VLM zero-shot `mode_hint` | **52.08%**（25/48） | 0.5128 | 未训练，`unknown` 单独统计；本次测试无 unknown |
| 以 Kimi 特征训练 MLP（`vlm_full`） | **52.08%**（25/48） | 0.5283 | 特征为 Kimi 间距序列 + 类型候选 + 置信度 |
| 以 CV 测距特征训练 MLP（`cv_gaps_only`） | **95.83%**（46/48） | 0.9582 | 只用程序从图像测量的间距序列，不用 Kimi 文本提示 |

`vlm_full` 的混淆矩阵（行是真值、列是预测）：

```text
free   -> [9, 3, 4]
spring -> [3, 8, 5]
rigid  -> [0, 8, 8]   （列顺序 free, spring, rigid）
```

CV 基线几乎消除了 free 误判：free 16/16 正确，spring 14/16，rigid 16/16。

按提案来源看，在 45 个 Kimi 原始提案测试样本中，VLM 特征模型准确率为 51.11%，CV 特征模型为 95.56%；另外 3 个程序扩展测试样本量太小，不能据此比较来源优劣。

### 测距与刚度回归

测试集间距误差：

- CV 图像测距相对仿真真值 MAE：**0.00327 m**；
- Kimi VLM 估计间距相对仿真真值 MAE：**0.13617 m**；
- Kimi 估计间距误差约为 CV 测距误差的 **41.7 倍**。

弹性连接刚度回归（测试集仅 16 条）：

| 特征来源 | 刚度 MAE（N/m） | 对数均值基线 MAE | 测试 R² |
| --- | ---: | ---: | ---: |
| Kimi VLM 估计间距 | 9.80 | 13.90 | 0.261 |
| CV 程序测距 | 7.05 | 13.90 | 0.602 |

这说明 Kimi 特征不是完全无信息：它在刚度任务上超过了均值基线，`R²` 为正；但用于三分类时没有帮助小模型提升。

### 补充对照：精确 CV 测距交给 Kimi 文本推理

将同样的 48 个测试样本的程序测距序列和真实时间戳交给 `k3.2-flash` 文本推理，不输入图像，结果：

- 准确率：**62.50%**（30/48）；
- Macro F1：**0.6085**；
- 混淆矩阵：`free: 15/16 正确，spring: 10/16 正确，rigid: 5/16 正确`。

同一批 CV 测距特征训练的小 MLP 达到 95.83%，而 Kimi 文本模型只有 62.50%。这说明除了“看图测距误差”外，当前模型也不擅长从短数值序列直接做这种动力学反演。

### 产物

- 数据集：`dataset.json`、逐样本仿真 JSON 和 192 张观察拼图；
- 原始模型记录：`llm_scenario_calls.jsonl`、`annotations.json`；
- 训练指标：`training/training_metrics.json`；
- 分类权重：`training/classifiers.pt`；
- 文本推理补充对照：`training/text_llm_measurement_metrics.json`；
- 真值/CV/Kimi 曲线对比图：`training/observation_comparison.png`。

## 结果解释与下一步

这批验证说明三件事：

1. **数据—训练闭环可用。** 同样的数据划分和训练代码下，CV 特征能学到很好的隐藏连接识别能力，排除“训练代码完全跑不通”的问题。
2. **当前 Kimi 直接承担精确运动测量不可靠。** 部分视觉样本把多个间距重复成近似常数或只保留粗略趋势，导致真实的相对运动信息被抹掉。它仍会给出很高的置信度，因此置信度不能直接当质量指标。
3. **Kimi 不宜替代数值跟踪/力学反演。** 即使输入精确 CV 测距，文本推理也没有超过一个简单数值模型。更符合 Observer 总纲的分工是：程序/CV 做连续测量，VLM 做可见证据与异常理解，LLM 做结构先验、候选假设和事件解释；世界模型或数值模型负责状态估计与预测。

需要注意的限制：

- 这是 192 条、两物元、一维主运动的解析任务，不能代表 Unreal 场景或通用世界模型；
- 当前是单数据集、单次随机分层划分，尚未做多随机种子和严格场景族外推；
- `rigid` 用有限刚度模拟并在初态偏离平衡，部分序列与阻尼 spring 外观接近，任务本身存在类间重叠；
- 训练小模型的高准确率不能直接解释为已经具备真实世界泛化能力。

下一轮建议按以下顺序改进：

1. 把 VLM 的职责从“估计 8 个精确间距”改为“输出事件、遮挡、相对运动方向和异常候选”，精确位置交给跟踪/几何程序；
2. 使用 CV 或专用跟踪器输出的位置、速度、振荡频率、阻尼特征，训练隐连接识别模型；
3. 将 Kimi 的 `mode_hint` 与程序测量特征合并，检查 LLM/VLM 是否能提供增量信息，而不是强行取代测量；
4. 在干净官方 Unreal/Chaos 环境实现同一任务，验证本批结论是否只来自解析仿真器。
