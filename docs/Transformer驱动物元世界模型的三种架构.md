# Transformer 驱动物元世界模型的三种架构

> 2026-12-26 · 技术讨论存档。开篇的“第十二节”讨论“未来 Transformer 能否成为整个世界模型的核心”。实验进展以讲解时点为准，文中提出的融合方案和后续实验属于研究设想。

第十二节其实涉及一个比当前 P2 实验更加根本的问题：

**能不能像 GPT 学习语言的演化规律一样，让 Transformer 学习物理世界的演化规律？**

如果可以，那么未来整个项目的核心架构就可能发生变化。Transformer 可以逐渐承担世界状态理解、历史记忆、物理规律学习、未来状态预测等工作，GNN、物理引擎和局部精细模型则与它协同工作。

甚至可以进一步思考，能否训练一个专门处理物理世界的基础模型（Foundation Model），让它学习不同材料、不同结构、不同物体之间具有共性的物理规律。

这与目前训练一个专门预测玻璃断裂的神经网络，具有非常不同的研究意义。

我会从最基础的原理出发，详细介绍上一条回答中的三种架构，以及我认为最适合你当前项目的技术方向。

另外，我刚刚重新只读检查了项目。**P2 主实验已经完成，P2-A、P2-B 均已通过事前设定的验收标准，机器汇总给出的结论是 `RELEASE_TO_P3`。** 目前还在进行补充复核。这个最新结果也为下面的架构讨论提供了一些非常有价值的依据。

---

## 一、从 GPT 的工作原理开始思考世界模型

### 1.1 GPT 实际上在学习什么？

你可以暂时把 GPT 看成一个非常复杂的函数。

```python
def GPT(previous_tokens):
    return probability_of_next_token
```

例如：

```text
输入：

我们生活的地球围绕着

输出概率：

太阳    97%
月球     1%
地球     0.1%
其他     1.9%
```

然后把预测出来的 Token 加入历史，再继续预测。

```python
tokens = tokenizer.encode("我们生活的地球围绕着")

while True:

    probabilities = model(tokens)

    next_token = sample(probabilities)

    tokens.append(next_token)
```

经过大量数据训练，模型可以学习到很多不同层面的规律。

- 字词之间的关系。
- 语法结构。
- 上下文关联。
- 世界知识。
- 编程语言。
- 部分逻辑推理与数学规律。

从数学上，可以将它写成：

$$
P(x_{t+1}\mid x_1,x_2,\ldots,x_t)
$$

意思是，已知前面出现的所有 Token，预测下一个 Token 的概率分布。

现在我们换一种输入。

---

### 1.2 如果 Token 代表物理世界，会怎样？

假设我们把一个小球的物理状态编码成 Token。

```python
ball_token = {
    "position": [0, 10, 0],
    "velocity": [0, -2, 0],
    "mass": 1.0,
    "radius": 0.5,
    "material": "rubber"
}
```

然后连续记录它的运动。

```text
T0：小球在 10 米高处

T1：小球在 9.95 米高处

T2：小球在 9.80 米高处

T3：小球在 9.56 米高处

T4：？
```

如果使用 Transformer 进行训练：

```python
future_state = transformer([
    state_T0,
    state_T1,
    state_T2,
    state_T3
])
```

它是否能够通过大量样本学习自由落体？

进一步增加训练数据：

```text
小球自由落体
小球碰撞墙壁
小球碰撞另一颗小球
小球落在弹簧上
小球落在玻璃上
小球落入水中
小球撞击一块木板
……
```

如果数据、模型结构和训练方法合适，它就有机会逐渐学习这些场景中的动力学关系。

对于物理世界，我们可以将预测目标写成：

$$
P(G_{t+\Delta t}\mid G_{\leq t}, A, E,\Delta t)
$$

其中：

| 符号 | 含义 |
|---|---|
| $G_t$ | 当前物理世界状态 |
| $G_{\leq t}$ | 当前以及历史世界状态 |
| $A$ | 施加的动作，例如推、拉、撞击 |
| $E$ | 重力、外部驱动、环境条件 |
| $\Delta t$ | 希望向未来推演多长时间 |
| $G_{t+\Delta t}$ | 未来物理世界状态 |

代码可以抽象成：

```python
future_world = transformer.predict(
    history=world_history,
    action=current_action,
    environment=environment,
    delta_time=0.1
)
```

如果能够一直运行下去：

```python
while True:

    future_world = transformer.predict(
        history,
        action,
        environment,
        delta_time
    )

    history.append(future_world)

    render(future_world)
```

这就构成了一个神经网络驱动的物理世界模型。

但这里存在一个比语言模型更加困难的问题。

---

## 二、物理世界为什么比语言更难建模？

### 2.1 语言天然具有序列结构

一句话通常可以排列成：

```text
我 → 今天 → 上午 → 去了 → 公司
```

每一个 Token 都有相对明确的位置。

但物理世界具有空间、时间和结构三个维度的关系。

假设我们有一辆汽车。

```text
                 汽车
                  │
       ┌──────────┼──────────┐
       │          │          │
      车身       底盘       发动机
       │          │          │
   ┌───┴───┐      │      ┌───┴───┐
  车门    玻璃    悬挂    活塞    曲轴
                  │
             ┌────┴────┐
            左轮       右轮
```

这些零件之间存在复杂关系。

- 车门通过铰链与车身连接。
- 轮胎通过悬挂与底盘连接。
- 发动机与传动系统连接。
- 轮胎与地面产生接触。
- 不同材料具有不同的刚度和破坏阈值。
- 汽车在不同时刻有不同的位置与运动状态。

也就是说，物理模型既需要理解当前空间结构，又需要理解结构随时间如何变化。

```text
                       时间维度 →

                T1       T2       T3       T4

车身             ●        ●        ●        ●
                 │        │        │        │
车门             ●        ●        ●        ●
                 │        │        │        ╳
铰链             ●        ●        ●        ●
                 │        │        │
玻璃             ●        ●        ●        ● ● ●
                                         发生破碎
```

而且，物理世界的结构会改变。

一个玻璃杯可能会变成几十个碎片，两个原本没有连接的物体可能突然发生接触。

因此，世界模型需要处理：

1. **空间关系**，谁与谁相互作用。
2. **时间关系**，过去如何影响未来。
3. **拓扑关系**，哪些连接存在、断裂或者新建。
4. **隐藏状态**，哪些重要物理信息没有被直接观察到。
5. **外部干预**，如果换一种动作，将发生什么。
6. **物理约束**，哪些结果在物理上不允许发生。

这也是为什么上一条回答中提出了三种不同的 Transformer 融合架构。

---

## 三、方案一：GNN 负责空间，Transformer 负责时间

这是最容易结合当前项目实现的一种方案。

它可以理解成对现有模型进行模块化升级。

### 3.1 整体架构

```mermaid
flowchart TD
    A1["T1 时刻的物元图"] --> B1["空间 GNN"]
    A2["T2 时刻的物元图"] --> B2["空间 GNN"]
    A3["T3 时刻的物元图"] --> B3["空间 GNN"]
    A4["T4 时刻的物元图"] --> B4["空间 GNN"]

    B1 --> C1["空间特征 H1"]
    B2 --> C2["空间特征 H2"]
    B3 --> C3["空间特征 H3"]
    B4 --> C4["空间特征 H4"]

    C1 --> D["时间 Transformer"]
    C2 --> D
    C3 --> D
    C4 --> D

    E["未来动作与物理时间"] --> D

    D --> F["未来隐藏状态 H5"]
    F --> G["物理状态解码器"]
    G --> H["未来物元图 G5"]

    style D fill:#fbbf24,stroke:#b45309,color:#451a03
    style G fill:#d1fae5,stroke:#059669,color:#064e3b
```

注意，图中的四个 GNN 可以共享同一套模型参数。

它们只是分别处理不同时间的输入数据。

可以将整个架构写成：

```python
class WorldModel:

    def __init__(self):

        self.spatial_encoder = GNN()

        self.temporal_model = Transformer()

        self.physics_decoder = PhysicsDecoder()

    def predict(self, history, action):

        spatial_features = []

        for world in history:

            features = self.spatial_encoder(world)

            spatial_features.append(features)

        future_features = self.temporal_model(
            spatial_features,
            action
        )

        future_world = self.physics_decoder(
            future_features
        )

        return future_world
```

这里面最重要的是三个模块。

- Encoder，编码器。
- Transformer，时间演化模型。
- Decoder，解码器。

---

### 3.2 第一步，使用 GNN 将物理世界编码

我们继续使用当前 1,600 个物元的材料实验。

假设每一个物元具有以下数据。

```python
node = [
    position_x,
    position_y,

    velocity_x,
    velocity_y,

    mass,
    damage,

    material_feature,
    stress_feature
]
```

每一个物元有 8 个初始数值。

因此：

```python
nodes.shape = [1600, 8]
```

另有 15,130 条物理连接，每条连接拥有自己的属性。

```python
edges.shape = [15130, 6]
```

然后通过 GNN 进行编码。

```python
H = gnn(nodes, edges)
```

假设每一个物元最终得到 128 维隐藏表示：

```python
H.shape = [1600, 128]
```

这时候每个物元的隐藏表示中，除了自身状态之外，还可以包含周围其他物元的信息。

例如，某个物元原始数据仅仅是：

```python
{
    "velocity": 0.2,
    "damage": 0.3
}
```

经过 GNN 后，它的隐藏表示可能已经编码了以下关联：

- 左侧连接正在快速损伤。
- 右侧连接已经接近断裂。
- 当前物元正在受到非对称拉力。
- 该物元位于裂纹附近。
- 周围物元的运动趋势正在发生变化。

这些关系最终通过浮点向量来表达。

---

### 3.3 第二步，让 Transformer 读取历史隐藏状态

现在我们保存过去 16 个时刻的 GNN 输出。

```python
history_features.shape = [
    16,      # 时间
    1600,    # 物元
    128      # 每个物元的隐藏特征
]
```

一种简单的实现是，让每个物元分别读取自己的历史。

```python
for node_id in range(1600):

    history = history_features[:, node_id, :]

    future[node_id] = transformer(history)
```

实际工程中可以将这些物元放在同一个 Batch 中并行计算。

```python
X = history_features.transpose(0, 1)

# [1600, 16, 128]

future = transformer(X)
```

这意味着每个物元都拥有自己的时间序列。

```text
物元 A：A1 → A2 → A3 → A4 → … → A16
物元 B：B1 → B2 → B3 → B4 → … → B16
物元 C：C1 → C2 → C3 → C4 → … → C16
```

Transformer 可以学习每个物元的损伤历史、运动趋势、受力变化。

而每个时刻的 GNN 已经提前将局部邻居的信息编码进去了。

这就是空间与时间分开建模的基本原理。

---

### 3.4 为什么需要历史信息？当前状态难道不够吗？

这是整个研究方向中一个非常关键的问题。

从经典动力学来看，如果我们已经拥有系统的完整物理状态、全部材料参数以及外部条件，那么在确定性系统中，当前状态理论上就可以决定未来。

例如：

```python
next_state = physics_engine(
    current_state,
    external_force,
    dt
)
```

但在真实世界中，很多状态是隐藏的。

假设两块玻璃在当前时刻的外观几乎完全相同。

```text
玻璃 A                  玻璃 B

██████████              ██████████
██████████              ██████████
██████████              ██████████
```

其中：

- 玻璃 A 是一块全新的玻璃。
- 玻璃 B 昨天被锤子敲击过，内部已经出现微小损伤。

当前的外部观察可能无法分辨它们。

但如果模型能够看到之前发生的事情，就有可能建立不同的内部状态估计。

```python
history_A = [
    normal,
    normal,
    normal
]

history_B = [
    normal,
    impact,
    vibration,
    apparent_recovery
]
```

即使它们现在的位置、速度相同，历史信息也可能帮助模型预测下一次撞击会产生不同的结果。

#### 当前项目中恰好存在一个非常具体的例子

我检查了当前使用的[近场动力学仿真器](../tools/physon_amd/v3_p0/pd_reference_v4.py#L153)。

它采用了这样的损伤增长规则，简化以后如下：

```python
soft_limit = fracture_threshold * 0.55

damage_increment = max(
    stretch - soft_limit,
    0
) * 2.5 * dt
```

当连接的拉伸程度超过真实断裂阈值时，就会断裂。

```python
if stretch > fracture_threshold:
    broken = True
```

假设有两条连接。

| 属性 | 连接 A | 连接 B |
|---|---:|---:|
| 当前应变 | 0.050 | 0.050 |
| 隐藏断裂阈值 | 0.055 | 0.075 |
| 当前是否断裂 | 否 | 否 |

模型不知道它们的真实断裂阈值。

但按照当前仿真器的公式，在一个 `dt=0.03` 的内部子步中，如果两条连接都还没有断裂、损伤未饱和，且应变保持在 0.050：

连接 A 的损伤增量：

$$
(0.050-0.055\times0.55)\times2.5\times0.03
=0.00148125
$$

连接 B 的损伤增量：

$$
(0.050-0.075\times0.55)\times2.5\times0.03
=0.00065625
$$

虽然当前应变完全相同，A 的损伤增长速度却约为 B 的 2.26 倍。

接下来如果应变增加到 `0.060`：

- A 会超过其断裂阈值。
- B 仍低于其断裂阈值。

因此，模型可以尝试根据过去受到的外力与产生的损伤变化，推断材料内部连接的脆弱程度。

**这实际上就是通过历史物理响应推断隐藏物理属性。**

这件事非常重要。

当前 P1 通过人工提供损伤变化率、应变变化率等特征，已经获得了相当大的收益。Transformer 可以进一步研究能否从更长、更复杂的历史中自动提取有价值的信息。

不过，小范围历史差分已经可以解决的问题，未必需要 Transformer。要验证它的必要性，就应该给它更复杂的加载历史、不同材料响应和部分不可观测状态。

---

### 3.5 第三步，解码成未来的物理世界

Transformer 输出的仍然是一组隐藏向量。

```python
future_features.shape = [1600, 128]
```

需要将这些隐藏向量转换成可以使用的物理状态。

可以设计多个输出头。

```python
class PhysicsDecoder:

    def forward(self, features):

        delta_velocity = self.velocity_head(features)

        delta_position = self.position_head(features)

        damage_rate = self.damage_head(features)

        fracture_probability = self.fracture_head(
            features,
            connections
        )

        return {
            "delta_velocity": delta_velocity,
            "delta_position": delta_position,
            "damage_rate": damage_rate,
            "fracture_probability": fracture_probability
        }
```

再通过明确的物理计算进行更新。

```python
world.velocity += delta_velocity

world.position += world.velocity * dt

world.damage += damage_rate * dt
```

断裂则需要根据概率和事件判定规则，决定是否更新连接状态。

```python
if fracture_event_occurs(link):
    link.broken = True
    link.damage = 1.0
```

这里还可以进一步选择，让神经网络直接预测内力、冲量或对已有物理计算的修正量，再使用物理积分器推进位置与速度。

我更倾向于优先验证这种方式，因为它允许我们保留明确的守恒约束和外力处理方式。

---

### 3.6 这种架构在学术界有没有类似研究？

有，而且存在与当前项目非常接近的研究。

2022 年 ICLR 的论文：

[Predicting Physics in Mesh-reduced Space with Temporal Attention](https://arxiv.org/abs/2201.09113)

其核心思路是：

1. 使用图神经网络编码高分辨率物理网格。
2. 将网格压缩为更紧凑的隐藏表示。
3. 使用 Transformer 风格的时间注意力预测隐藏状态的演化。
4. 将预测结果恢复到高分辨率物理网格。

论文在多个流体动力学任务中验证了长时间推演能力。

这与我们正在讨论的第一种方案很接近，也与当前项目的粗细尺度研究存在直接联系。

当然，流体动力学中的验证结果不能直接证明它在材料断裂、动态拓扑和刚体碰撞中同样有效。这些需要独立实验。

---

## 四、方案二：Transformer 同时处理空间和时间

第一种方案中，我们将空间和时间分别交给两个模型处理。

现在进一步思考：

**能否让 Transformer 自己理解物元之间的空间关系、时间关系和相互作用？**

这是第二种方案。

从研究角度来看，它具有更统一的建模形式。

### 4.1 将整个物理世界 Token 化

假设我们有三个物元。

```text
A ───── B ───── C
```

它们在三个时刻分别拥有不同的状态。

```text
              T1       T2       T3

物元 A         A1       A2       A3

物元 B         B1       B2       B3

物元 C         C1       C2       C3
```

可以将它们展平成一个 Token 序列。

```python
tokens = [
    A1, B1, C1,
    A2, B2, C2,
    A3, B3, C3
]
```

但是，为了让模型理解它们，每个 Token 必须包含合理的结构信息。

例如：

```python
token = {
    "physical_state": physical_features,

    "spatial_position": position,

    "temporal_position": time,

    "material": material_features,

    "object_identity": object_features,

    "topology": connection_features
}
```

然后映射成统一的向量。

```python
embedding = (
    state_encoder(physical_state)
    + spatial_encoder(position)
    + temporal_encoder(time)
    + material_encoder(material)
    + identity_encoder(object_features)
)
```

最终进入 Transformer。

如果显式表达物元连接的关系，还可以在注意力计算中加入边属性和连接掩码。

这样模型有机会同时理解多个维度上的关系。

---

### 4.2 Transformer 可以建立什么样的关联？

考虑一个更具体的例子。

一颗钢球撞击玻璃板。

```text
T1

钢球 ● →

            │
            │ 玻璃
            │


T2

         ●→ │
            │
            │


T3

           ●│
           ╱│╲
          ╱ │ ╲
         出现裂纹


T4

           ●   ·
             ·   ·
           ·   ·
```

我们想预测 T4 时刻某个玻璃物元 D 的运动。

在联合时空 Transformer 中，这个物元对应的查询可以关注：

```text
T1 的钢球速度
       │
       │
T2 的钢球位置 ─────────┐
                      │
T3 的接触节点 ─────────┤
                      │
T3 的相邻裂纹 ─────────┼──→ T4 的物元 D
                      │
T1–T3 的材料损伤历史 ───┘
```

这样就具有一种很有价值的能力。

模型能够在一次注意力计算中，建立距离比较远、时间跨度比较长的特征关联。

例如：

- 之前的撞击如何影响后续裂纹发展。
- 左侧断裂如何改变右侧的受力状态。
- 一个物体的运动如何影响另一个接触物体。
- 远处的固定端如何影响当前局部形变。

普通局部 GNN 通常需要经过多层消息传递，才能将远处的信息传播过来。

全局注意力可以缩短网络中的信息传播路径。

但这只是计算网络拥有了建立这些关联的能力。物理因果关系是否正确，仍然需要明确的结构约束和验证。

---

### 4.3 连接关系如何进入 Transformer？

普通语言模型的 Token 存在序列位置。

物理模型除了时间和空间位置之外，还需要知道哪些物元之间存在真实的物理连接。

例如：

```text
A ─── B       C ─── D
```

假设 B 和 C 在空间上非常接近，但它们属于两块尚未接触的玻璃。

此时，模型需要区分：

- 空间位置接近。
- 存在实际物理连接。
- 即将发生接触。
- 已经断裂、失去连接。

我们可以在注意力计算中加入物理关系。

传统注意力公式：

$$
Attention(Q,K,V)=
Softmax\left(\frac{QK^\top}{\sqrt d}\right)V
$$

不用担心这个公式。

它的基本含义是，计算两个 Token 之间的关联程度，然后根据关联程度聚合信息。

加入物理关系后，可以设计成：

$$
Score_{ij}=
\frac{Q_iK_j^\top}{\sqrt d}
+B_{ij}^{space}
+B_{ij}^{time}
+B_{ij}^{link}
+M_{ij}
$$

其中：

| 部分 | 作用 |
|---|---|
| $Q_iK_j^\top$ | 神经网络学习得到的关联程度 |
| $B^{space}$ | 相对距离、方向等空间信息 |
| $B^{time}$ | 两个状态之间的时间间隔 |
| $B^{link}$ | 刚度、损伤、连接类型等属性 |
| $M$ | 限制不允许的信息交互 |

可以简化成：

```python
score = neural_similarity(node_i, node_j)

score += spatial_bias(relative_position)

score += time_bias(delta_time)

score += connection_bias(link_properties)

if interaction_is_forbidden:
    score = -infinity
```

这里需要注意，物理连接通道、接触通道和远距离场作用通道可以采用不同规则。

一条连接断裂后，应当移除通过原连接传递弹性力的路径，但两个碎片未来依然可能发生碰撞。

这正是物元图表示的重要意义。

---

### 4.4 这个方案最大的困难，算力爆炸

Transformer 的标准全局注意力需要计算所有 Token 之间的关联。

如果有 $N$ 个 Token，那么关联数量大致为：

$$
N^2
$$

如果同时有 $N$ 个物元和 $T$ 个历史时刻，那么整个序列的长度为：

$$
L=N\times T
$$

完整注意力的关系数量为：

$$
L^2=N^2T^2
$$

以当前项目为例。

| 物元数量 | 历史步数 | Token 总量 | 每个注意力头的位置对数量 |
|---:|---:|---:|---:|
| 100 | 16 | 1,600 | 256 万 |
| 1,600 | 16 | 25,600 | 6.55 亿 |
| 10,000 | 16 | 160,000 | 256 亿 |
| 100,000 | 16 | 1,600,000 | 2.56 万亿 |
| 1,000,000 | 16 | 16,000,000 | 256 万亿 |

如果直接显式存储八个注意力头的 FP16 分数矩阵，单个样本、单层的数据规模大约为：

| 物元规模 | 稠密注意力分数矩阵 |
|---:|---:|
| 100 | 39 MiB |
| 1,600 | 9.77 GiB |
| 10,000 | 381 GiB |
| 100,000 | 37.25 TiB |
| 1,000,000 | 约 3.64 PiB |

这些数字还没有包含模型的其他激活、参数和梯度。

FlashAttention 一类的高效实现可以避免显式保存完整注意力矩阵，从而显著降低内存需求。但对于标准精确全局注意力，计算关系数量仍会随着序列长度平方增长。

因此，百万物元世界如果采用完整的时空全连接注意力，成本将非常高。

这时候就需要引入几个重要的优化思想。

---

### 4.5 优化方法一：空间与时间分解注意力

原始方式是：

```text
所有物元 × 所有时刻

全部互相计算注意力
```

可以改成两步。

#### 第一步，空间注意力

```text
T1：A1 ←→ B1 ←→ C1

T2：A2 ←→ B2 ←→ C2

T3：A3 ←→ B3 ←→ C3
```

每个时刻内部学习空间关系。

#### 第二步，时间注意力

```text
A1 ←→ A2 ←→ A3

B1 ←→ B2 ←→ B3

C1 ←→ C2 ←→ C3
```

每个物元分别学习自己的历史。

在网络中交替执行。

```python
for layer in layers:

    x = spatial_attention(x)

    x = temporal_attention(x)

    x = feed_forward(x)
```

它和方案一很相似，区别在于这里可以将空间与时间注意力直接统一到同一个网络的多个内部层中，反复交换信息。

计算关系数量从：

$$
N^2T^2
$$

降低为：

$$
TN^2+NT^2
$$

以当前 1,600 个物元、16 步历史计算：

| 方法 | 注意力位置对数量 |
|---|---:|
| 完整时空注意力 | 655,360,000 |
| 分解空间与时间注意力 | 41,369,600 |

约减少到原来的 **1/15.8**。

有一个可以参考的研究是 ICML 2021 的 [TimeSformer](https://proceedings.mlr.press/v139/bertasius21a.html)，它在视频理解任务中研究了空间注意力与时间注意力的分离方式。

它的任务与物理仿真不同，但空间和时间分解的架构思想值得借鉴。

---

### 4.6 优化方法二：稀疏物理注意力

物理世界中，并非每一个物元都会在同一个时间步直接对世界中其他所有物元产生局部接触作用。

例如一辆汽车左前轮的轮胎局部形变，不一定需要直接读取另一辆远处汽车的所有细粒度物元。

可以将注意力范围限制在：

- 真实连接的物元。
- 接近或者正在接触的物元。
- 邻近空间区域。
- 相关的父级结构。
- 特定场作用范围。
- 历史上存在相关交互的状态。

假设每个物元平均只需要关注 20 个空间邻居。

那么注意力位置对的数量可以近似降低为：

$$
TNK+NT^2
$$

其中 $K$ 为邻居数量。

代入当前项目：

$$
16\times1600\times20+
1600\times16^2
=921600
$$

| 方案 | 注意力位置对数量 | 相对完整注意力的缩减倍数 |
|---|---:|---:|
| 完整时空注意力 | 655,360,000 | 1 |
| 空间时间分解 | 41,369,600 | 约 15.8 |
| 局部空间注意力 + 时间注意力 | 921,600 | 约 711 |

这是理论上的注意力关系数量比较，不能直接当作 GPU 加速倍数。实际速度还取决于索引、显存带宽、稀疏算子和并行效率。

这也正好对应 SE 路线图中 P3 需要研究的稀疏图注意力。

另外，当前 P1 的 Edge-QKV 虽然在语义上只对图中邻居进行注意力聚合，但内部实现仍然构造了局部补丁的稠密注意力矩阵。未来可以进一步改为真正的稀疏计算。

---

## 五、方案三：分层物理世界模型

**这是我个人最看好、也最符合当前项目已有积累的一种整体架构。**

它可以同时结合：

- 物元图。
- Transformer。
- 图神经网络。
- 物理引擎。
- 自适应计算。
- 隐藏结构推断。
- Observer。
- 长期记忆。

我们首先从一个人类理解世界的例子开始。

---

### 5.1 人类是如何理解物理世界的？

假设你看到一个玻璃杯从桌子边缘掉下来。

你可能会立刻判断：

> 这个杯子要掉到地上了，并且可能会碎。

你不需要提前精确计算玻璃杯内部每一条微观连接的应力。

你会先进行不同层次的判断。

#### 第一层，整体物体

```text
这是一个玻璃杯。

它正在掉落。

下面是坚硬地面。
```

#### 第二层，关键事件

```text
即将发生碰撞。

玻璃可能发生破碎。
```

#### 第三层，局部物理

```text
杯底将首先接触地面。

接触处会受到很大的冲击。

裂纹可能从杯底附近开始扩展。
```

#### 第四层，微观结构

```text
具体哪些物理连接会断裂？

裂纹以怎样的方向扩展？

会形成多少独立碎片？
```

这些问题对于计算精度的需求完全不同。

如果我们能够让模型同样拥有不同尺度的表示，就有机会将大部分算力用于真正复杂的局部物理过程。

---

### 5.2 建立多层物元表示

假设我们有一个玻璃杯，可以将其表示成四个层级。

```text
L3：物体级
────────────────────────────

            一个玻璃杯


L2：部件级
────────────────────────────

       杯口   杯壁   杯底   把手


L1：区域级
────────────────────────────

       杯壁左侧   杯壁右侧
       杯底中心   杯底边缘
       把手连接处 ……

L0：细物元级
────────────────────────────

       ●──●──●──●──●
       │  │  │  │  │
       ●──●──●──●──●
       │  │  │  │  │
       ●──●──●──●──●
```

为了方便理解，这里自行用 L0–L3 表示物理空间尺度，和 SE 最早论文中的语义阶梯编号是不同概念。

每一层都可以具有自己的数据结构。

```python
class FinePhyson:
    position: Vector3
    velocity: Vector3
    mass: float
    damage: float
    connections: list


class Region:
    physons: list[FinePhyson]
    center_of_mass: Vector3
    average_velocity: Vector3
    stress_summary: Tensor
    damage_summary: Tensor


class Part:
    regions: list[Region]
    material_distribution: Tensor
    structural_features: Tensor


class Object:
    parts: list[Part]
    position: Vector3
    rotation: Quaternion
    velocity: Vector3
    total_mass: float
```

层与层之间保持映射关系。

```python
physon.parent_region

region.parent_part

part.parent_object
```

这样，当模型需要知道整个杯子的运动状态时，可以读取物体级 Token。

当模型需要研究杯底的局部破碎时，可以进入区域级与细物元级。

这种设计与层次化场景图、物理仿真中的多重网格，以及游戏引擎中的空间层次结构有一些相通之处。

---

### 5.3 Transformer 在这个架构中的核心位置

在分层架构中，我会考虑让 Transformer 主要作用于区域、部件以及物体级别的表示。

```mermaid
flowchart TD
    A["真实世界观测<br/>图像、视频、动作"] --> B["Observer<br/>建立并维护世界状态"]

    B --> C["细粒度物元图"]
    C --> D["局部空间 GNN 编码器"]

    D --> E["区域级 Token"]
    E --> F["部件级 Token"]
    F --> G["物体级 Token"]

    H["历史世界状态与事件"] --> I["多尺度时空 Transformer"]
    J["未来动作与环境条件"] --> I

    E --> I
    F --> I
    G --> I

    I --> K["未来宏观动力学"]
    I --> L["未来物理事件"]
    I --> M["区域计算收益与不确定性"]

    M --> N["自适应精算选区"]
    L --> N

    N --> O["细粒度 GNN / 局部物理求解"]

    K --> P["物理约束与粗细尺度融合"]
    O --> P

    P --> Q["更新物元位置、速度、损伤与连接"]

    Q --> R["新的世界状态"]
    R --> C
    R --> H

    style I fill:#fbbf24,stroke:#b45309,color:#451a03
    style O fill:#bfdbfe,stroke:#2563eb,color:#172554
    style P fill:#d1fae5,stroke:#059669,color:#064e3b
```

这时候 Transformer 将有机会承担以下工作。

#### 任务一，预测宏观世界的演化

例如：

```python
prediction = {
    "glass": {
        "position": [0.2, -0.3, 1.4],
        "velocity": [0.5, 0.1, -3.8],
        "rotation": [...]
    }
}
```

它可以学习物体在一段时间之后将处于什么状态。

#### 任务二，预测未来关键物理事件

例如：

```python
events = [
    {
        "type": "collision",
        "time": 0.32,
        "objects": ["glass", "floor"],
        "probability": 0.99
    },
    {
        "type": "fracture",
        "time": 0.33,
        "object": "glass",
        "region": "bottom_left",
        "probability": 0.86
    }
]
```

模型预测接下来哪里可能发生物理状态突变。

#### 任务三，判断哪些区域值得精算

```python
compute_priority = {
    "glass_bottom": 0.98,
    "glass_wall": 0.73,
    "glass_handle": 0.31,
    "table": 0.02,
    "distant_wall": 0.001
}
```

由此决定计算资源分配。

#### 任务四，维护对隐藏物理属性的估计

例如，经过多次轻微碰撞之后，模型更新自己对玻璃杯的判断。

```python
material_belief = {
    "estimated_stiffness": ...,
    "estimated_strength": ...,
    "estimated_hidden_damage": ...,
    "uncertainty": ...
}
```

这部分就开始与 SE 总纲中的 Observer、物理信念更新发生联系了。

以上是后续架构设想。当前模型尚未具备如此完整的任务覆盖。

---

## 六、分层架构最有价值的地方：让模型提前知道哪里需要计算

当前 P2-B 的选区逻辑可以大致概括为：

```python
current_hidden = coarse_model.encode(world)

scores = router(
    current_hidden,
    compute_budget
)

regions = top_k(scores)
```

这里有一个潜在的局限。

模型主要根据**当前时刻的状态和已有历史摘要**判断计算价值。

如果加入一个能够预测较远未来的 Transformer，我们可以研究是否可以让模型提前分配算力。

### 6.1 举个例子，一辆汽车即将撞墙

假设汽车距离墙壁还有两米。

```text
汽车  🚗  ───────────────→  墙壁
```

当前时刻：

- 汽车车头尚未形变。
- 前保险杠没有受到碰撞。
- 局部材料应变很低。
- 玻璃没有产生损伤。

如果只根据当前的应变进行选区，可能不会优先选择车头。

但是，如果模型结合运动速度、距离、运动方向以及历史状态进行预测，就可能发现：

```python
prediction = {
    "collision_probability": 0.99,
    "estimated_collision_time": 0.12,
    "contact_region": "front_bumper"
}
```

此时可以提前提高以下区域的计算精度：

- 前保险杠。
- 前防撞梁。
- 车身前部连接结构。
- 发动机舱连接位置。
- 潜在破碎的玻璃。

这样便从响应当前风险，进一步发展为预测未来计算需求。

### 6.2 当前选区与未来预测选区的差异

| 当前 P2 的选区 | 未来可以研究的 Transformer 选区 |
|---|---|
| 根据当前粗隐藏状态评分 | 根据历史及未来预测评分 |
| 重点处理当前物理响应 | 可以提前处理潜在事件 |
| 在给定起点分配预算 | 可以跨多个时间步分配预算 |
| 主要学习局部精算收益 | 可以学习后续误差累积带来的收益 |
| 当前根据 36 个候选区域排序 | 可扩展到多对象、多层级、可变化的区域集合 |

但这里还有一个非常重要的细节。

**物理风险高的区域，未必就是最值得投入算力的区域。**

假设有三个区域。

| 区域 | 断裂概率 | 低成本模型误差 | 精细模型误差 | 精算收益 |
|---|---:|---:|---:|---:|
| A | 99% | 0.01 | 0.005 | 0.005 |
| B | 51% | 0.40 | 0.08 | **0.32** |
| C | 10% | 0.15 | 0.14 | 0.01 |

A 几乎肯定会断裂，但低成本模型已经能够正确判断。

B 处于一个非常难以判断的临界状态，精细计算能够显著提高准确性。

因此，从有限算力的角度，B 可能比 A 更值得精算。

未来 Transformer 可以研究的目标是：

$$
Value(region)=
\frac{
\text{预计能够减少的未来预测误差}
}{
\text{额外投入的计算成本}
}
$$

这可以理解成系统在学习如何使用自己的计算资源。

---

## 七、当前 P2 的最新实验，已经给出了一个重要提示

这个部分值得特别关注，因为它直接决定我们未来是否应该优先增加 Transformer。

我刚才读取了主线程最新生成的 P2 实验结果。

[主实验机器汇总](../results/amd_v03_p2/analysis/summary.json)

### 7.1 P2-A，长期动力学推演

正式测试集中的位置误差结果：

| 模型 | 第 16 步平均位置误差，仿真格距 |
|---|---:|
| 恒速度外推 | 0.096670 |
| 仅使用已知伺服外力模型 | 0.015484 |
| 单步训练神经网络 A1 | 0.003816 |
| 多步训练神经网络 AM | 0.002017 |
| 多步训练后增加推理投影 AM+P | 0.002014 |
| **多步训练 + 内力投影 AP** | **0.001992** |

相比 A1，AP 在第 16 步的位置误差下降了约 **47.8%**。

同期质心速度误差也有明显下降。

但这里有一个非常重要的观察。

目前这个粗尺度模型并没有使用时间 Transformer，就已经能够通过多步训练、历史物理特征和显式动力学约束获得明显改善。

因此，后续必须认真验证：

> 在已有这些能力的情况下，Transformer 还能额外学习到什么？

这比直接加入一个更大的网络更加重要。

[动力学测试数据](../results/amd_v03_p2/analysis/dynamics.csv)

---

### 7.2 P2-B，自适应计算选区

P2-B 也已经取得了主实验结果。

在只允许使用 20% 精细计算预算时：

| 选区策略 | 断裂预测 F1 ↑ |
|---|---:|
| 完全不精算 | 0.2798 |
| 高绝对应变 | 0.3507 |
| 随机选择 | 0.3579 |
| 活动连接高应变 | 0.3593 |
| 根据基础预测的不确定性选择 | 0.3810 |
| **学习型选区器** | **0.3960** |
| 根据真实 NLL 收益进行事后选择 | 0.4212 |
| 全部区域都进行精算 | 0.8269 |

最新主实验中，学习型选区已经在预定的三个预算档位上，通过了相对随机和两种高应变策略的比较。

同时，实际运行时间也进行了测量。

| 精算预算 | F1 | 相对全量精算的实测推理加速 |
|---:|---:|---:|
| 0% | 0.2798 | 49.87 倍 |
| 10% | 0.3410 | 9.01 倍 |
| 20% | 0.3960 | 4.94 倍 |
| 约 33% | 0.4691 | 3.09 倍 |
| 50% | 0.5608 | 2.06 倍 |
| 75% | 0.7049 | 1.36 倍 |
| 100% | 0.8269 | 1 倍 |

这里计时的是当前断裂预测路径，不能将它解释为整个物理世界仿真系统已经加速了相同倍数。

[选区实验数据](../results/amd_v03_p2/analysis/selection.csv) · [实际运行时间](../results/amd_v03_p2/analysis/timing.csv)

### 7.3 这些结果揭示了什么问题？

观察这两行：

```text
20% 精算，学习型选区器       F1 = 0.3960

20% 精算，NLL Oracle        F1 = 0.4212
```

再与下面这行比较：

```text
100% 精算                  F1 = 0.8269
```

问题就很明显了。

即使选区器能够非常准确地知道哪些区域能减少概率预测损失，大量未被选中的区域仍然使用比较弱的低成本模型。

而当前的低成本模型只利用拉伸率进行逻辑回归。

所以，如果此时把 Router 从几十万参数的 MLP 改成一个强大的 Transformer，也未必能解决主要问题。

因为 Transformer 即使完美地选择了 20% 的区域，另外 80% 的区域还是需要具有基本的物理预测能力。

需要强调，`0.4212` 是根据 NLL 收益进行最优选择后得到的 F1，它并非 20% 预算下的 F1 理论上限。

这也是主线程目前额外登记了以下研究的原因：

[P2 补充复核：低预算的精度损失来自哪里](PROTOCOL-v0.3-P2-review.md)

其中准备进一步测试：

- 使用更强的低成本逐边神经网络。
- 在固定选区条件下单独替换低成本模型。
- 重新训练对应的选区器。
- 计算真正以 F1 最大化为目标的事后选区上限。
- 使用新生成的独立场景以及更高材料差异进行验证。

我认为这个方向非常合理。

它将帮助我们区分，未来究竟应该增强选区器、增强底层物理模型，还是引入承担更高层任务的 Transformer。

---

## 八、如果让我设计，我会怎样将 Transformer 真正接入当前项目？

结合目前已经拥有的模型，我会建议从一个相对具体的架构开始。

也就是：

**保留细尺度图神经网络和显式物理约束，以粗尺度时空 Transformer 作为世界状态演化的候选主干。**

下面是它与当前架构的主要区别。

### 8.1 当前实际架构

我检查了当前 [coarse.py](../tools/physon_amd/v3_p2/coarse.py#L16)，它的核心逻辑可以简化成：

```python
def forward(inputs, state, future_actions):

    # 在推演起点计算一次空间隐藏状态
    hidden = encode(inputs)

    context = process(hidden)

    for step in range(16):

        action = future_actions[step]

        force_change = neural_network(
            context,
            state,
            action
        )

        state = integrate(
            state,
            force_change
        )

    return state
```

这里有一个重要的架构特点：

**在一次多步推演开始时，空间上下文只编码了一次。**

随后 16 步的推演中，运动状态和内部修正量持续变化，但最初的空间隐藏表示保持固定。

这对于变化比较平缓的材料有可能已经足够。

但假设在第 5 步发生断裂：

```text
第 1 步

A ─── B ─── C ─── D


第 5 步

A ─── B  ╳  C ─── D


第 10 步

A ─── B          C ─── D
```

第 5 步之后，连接结构已经发生变化。

此时模型是否需要重新建立空间关系和内部状态？

我认为这是值得优先研究的问题。

尤其是对于真实世界中的破碎、接触、碰撞、分离等事件。

---

### 8.2 引入能够持续更新的世界隐藏状态

可以让每个粗物元维护两个层次的状态。

```python
class RegionState:

    # 显式物理状态
    position: Vector3
    velocity: Vector3
    mass: float
    damage: float

    # 可学习的隐藏状态
    latent: Tensor[128]

    # 连接关系
    neighbors: list[int]
```

每次模型推进之后：

```python
next_state = transformer(
    current_state,
    history,
    actions
)
```

既更新显式物理状态，也更新隐藏状态。

```python
region.position = next_position

region.velocity = next_velocity

region.damage = next_damage

region.latent = next_latent
```

这样就可以保存一些程序员没有明确写进数据结构、但模型通过训练认为对预测有价值的信息。

比如潜在的：

- 内部应力分布。
- 微观材料缺陷。
- 残余形变。
- 材料历史加载倾向。
- 物体内部连接松动程度。
- 尚未显式断裂的局部结构风险。

这些信息是否真的能被隐藏状态学到，还需要通过专门的读出和干预实验验证。

---

### 8.3 具体可以设计成什么形状？

沿用当前数据集：

```text
细物元数量           1,600

粗物元数量             100

历史步数                16

每个粗物元隐藏维度       128
```

Transformer 的输入：

```python
X.shape = [
    batch_size,
    16,
    100,
    128
]
```

也就是：

```text
          100 个粗物元
     ┌─────────────────┐
T1   │ ■ ■ ■ ■ ■ ■ ■ ■ │
T2   │ ■ ■ ■ ■ ■ ■ ■ ■ │
T3   │ ■ ■ ■ ■ ■ ■ ■ ■ │
...  │                 │
T16  │ ■ ■ ■ ■ ■ ■ ■ ■ │
     └─────────────────┘

每一个 ■ 代表一个128维物理隐藏向量
```

空间交互可以使用 GNN 或具有物理连接限制的注意力。

时间交互使用 Transformer。

```python
class PhysicsTransformerBlock:

    def forward(self, x, graph):

        # 同一时间的物元相互作用
        x = x + spatial_attention(
            x,
            graph
        )

        # 同一物元在不同时间的关联
        x = x + temporal_attention(x)

        # 对学到的特征进行非线性处理
        x = x + feed_forward(x)

        return x
```

将多个这样的 Block 叠加：

```python
class PhysicsTransformer:

    def __init__(self):

        self.layers = [
            PhysicsTransformerBlock()
            for _ in range(6)
        ]

    def forward(self, history, graph):

        x = history

        for layer in self.layers:
            x = layer.forward(x, graph)

        return x
```

这里的六层、128 维只是用于说明方案的候选配置，后续应当根据实验选择。

---

### 8.4 Transformer 应该输出什么？

这也是我认为整个架构设计中非常关键的部分。

可以设计多个输出头。

```text
                  Transformer
                       │
              世界隐藏表示 H
                       │
       ┌───────┬───────┼───────┬────────┐
       │       │       │       │        │
     动力学    损伤     事件    计算收益   不确定性
       │       │       │       │        │
     内力修正  损伤率   碰撞    精算价值   预测可信度
     冲量     断裂率   破碎    区域优先级  观测需求
```

例如：

```python
class WorldPrediction:

    delta_internal_force: Tensor

    damage_increment: Tensor

    fracture_probability: Tensor

    event_probability: Tensor

    computation_benefit: Tensor

    uncertainty: Tensor

    next_hidden_state: Tensor
```

这样 Transformer 就逐渐成为整个物理世界模型各个模块共享的时空特征主干。

不过，这里必须吸取之前 B3、B4 实验的经验。

如果所有输出头同时反向传播梯度：

```python
loss = (
    motion_loss
    + fracture_loss
    + event_loss
    + selector_loss
    + uncertainty_loss
)
```

它们之间可能发生严重的训练冲突。

可以先采用分阶段训练。

```python
# 第一阶段
train(world_transformer, motion_loss)

# 第二阶段
freeze(world_transformer)
train(fracture_head, fracture_loss)

# 第三阶段
train(event_head, event_loss)

# 第四阶段
train(router, computation_benefit_loss)

# 第五阶段
controlled_joint_finetuning()
```

等到独立能力得到验证后，再逐步测试联合训练。

---

## 九、一个完整的世界模型循环应该是什么样的？

将以上所有模块结合，可以得到如下未来架构。

```python
class PhysonWorldModel:

    def __init__(self):

        self.observer = Observer()

        self.graph_encoder = SpatialGNN()

        self.transformer = PhysicsTransformer()

        self.router = ComputeRouter()

        self.fine_solver = FinePhysicsModel()

        self.integrator = PhysicsIntegrator()

        self.memory = WorldMemory()

    def step(self, observation, action, dt):

        # 1. 从真实观测中修正当前世界
        world = self.observer.update(
            self.memory.current_world,
            observation
        )

        # 2. 编码当前空间结构
        spatial_features = self.graph_encoder(
            world.nodes,
            world.links
        )

        # 3. 聚合为多尺度物理表示
        coarse_tokens = build_region_tokens(
            spatial_features
        )

        # 4. 结合历史推演未来
        prediction = self.transformer(
            tokens=coarse_tokens,
            history=self.memory.history,
            action=action,
            delta_time=dt
        )

        # 5. 判断哪些区域值得精算
        regions = self.router.select(
            prediction,
            budget=0.2
        )

        # 6. 精细推演局部结构
        fine_result = self.fine_solver(
            world,
            regions,
            prediction
        )

        # 7. 融合宏观与局部计算
        combined = merge_predictions(
            prediction,
            fine_result
        )

        # 8. 更新位置、速度及损伤
        candidate = self.integrator.step(
            world,
            combined,
            dt
        )

        # 9. 更新断裂和接触关系
        candidate.update_topology()

        # 10. 保存预测状态，等待后续真实观测验证
        self.memory.append_prediction(candidate)

        return candidate
```

这里 Transformer 参与了实际世界状态的演化。

而物理约束、局部图神经网络和观察者继续承担它们各自擅长的任务。

还有一个非常重要的区别：

- 在没有新观测时，系统可以持续进行假设性推演。
- 当真实新观测到达时，系统可以比较预测和现实，修正世界状态。
- 由模型自身生成的预测，需要与外部已经确认的事实分别保存。

这就进一步回到了 SE 提出的以观察者为核心的世界模型总纲。

---

## 十、这个架构是否有机会像 GPT 一样产生更高层能力？

我认为，这是整个研究中最令人感兴趣的部分。

假设我们拥有一个可以接受不同物理结构和动作的 Transformer。

它的训练数据逐渐包含：

```text
刚体运动
弹簧振动
绳索拉伸
材料断裂
刚体碰撞
玻璃破碎
门与铰链
车辆碰撞
布料运动
多材料结构
机械装置
```

如果这些不同任务使用统一的物元表示、物理时间和动作接口，模型就有机会学习不同场景之间共享的规律。

例如：

#### 第一层，学习局部物理响应

```text
连接被拉伸
    ↓
应变增加
    ↓
损伤增长
    ↓
超过承载能力
    ↓
连接断裂
```

#### 第二层，学习物理结构的功能

```text
两个刚性部件
通过某种连接只允许相对旋转
    ↓
模型可能学到类似铰链的行为模式
```

#### 第三层，学习物体之间的事件关系

```text
物体失去支撑
    ↓
下落
    ↓
与其他物体碰撞
    ↓
发生形变或破碎
```

#### 第四层，学习反事实推演

```python
future_A = model.predict(
    world,
    action=push(force=10)
)

future_B = model.predict(
    world,
    action=push(force=100)
)
```

模型可以比较不同干预的后果。

#### 第五层，支持规划与决策

```python
for action in possible_actions:

    future = world_model.predict(
        current_world,
        action
    )

    score = evaluate(future)

best_action = select_best_action()
```

例如：

- 如何移动玻璃杯才能避免破碎？
- 如何将一个物体推到指定位置？
- 如何调整汽车运动避免碰撞？
- 在哪个位置施加最小的力可以使箱子打开？
- 如何选择一次试探动作来判断箱子内部是否存在重物？

这时，物理世界模型就可以为更高层的规划智能提供预测能力。

但需要谨慎理解这里的“涌现”。

**模型学习到物理预测能力，并不自动意味着它会形成具有明确语义的物体、概念、因果关系和意图。**

这也是 SE 第二篇和第三篇论文重点讨论的问题。

例如，模型可能准确预测铰链的运动，却没有形成可以被稳定识别、迁移和调用的“铰链”概念。

这些能力需要额外设计实验验证。

---

## 十一、我会怎样安排后续实验，判断 Transformer 是否值得成为核心？

如果以当前项目为基础，我会设计以下五组实验。这里是研究建议，没有改变主线程当前的执行计划。

### 实验一：Transformer 能否比现有动力学模型更好地利用历史？

保持当前数据集、输入信息、模型容量和测试场景尽量一致。

| 实验组 | 模型 |
|---|---|
| A | 当前 AP 粗动力学模型 |
| B | AP + 更丰富的人工历史差分 |
| C | AP + GRU 循环记忆 |
| D | AP + 时间 Transformer |
| E | AP + 空间时间交替 Transformer |

分别测试：

```text
1 步
4 步
8 步
16 步
32 步
48 步
```

比较：

- 位置误差。
- 速度误差。
- 动量误差。
- 断裂预测。
- 长期稳定性。
- 显存占用。
- 实际端到端推演速度。

尤其需要增加这样一个对照：

```python
history = shuffle_temporal_order(history)
```

如果打乱历史顺序后，Transformer 完全没有退化，就要怀疑它是否真正利用了时间关系，或者仅依赖了当前状态与加载时钟。

---

### 实验二：Transformer 能否自动推断隐藏材料？

这是我特别希望看到的一项实验。

准备两组输入。

第一组拥有完整物理信息：

```python
inputs = [
    position,
    velocity,
    damage,
    damage_rate,
    strain,
    strain_rate
]
```

第二组逐步减少仿真器直接提供的内部真值：

```python
inputs = [
    observed_position,
    observed_velocity,
    external_force
]
```

观察模型在以下输入条件中的表现。

| 实验 | 提供的信息 |
|---|---|
| A | 单帧位置 |
| B | 连续 4 帧运动 |
| C | 连续 16 帧运动 |
| D | 连续 32 帧运动 |
| E | 历史运动 + 已知外力 |
| F | 历史运动 + 主动试探动作 |
| Oracle | 全部真实材料参数 |

如果 Transformer 能够随着观测历史增加，逐渐提高对隐藏材料的预测能力，这将直接证明时间建模对于 Observer 的价值。

但还要设计无法从观测中区分材料的案例。

如果两种材料在当前全部历史观测下都产生完全相同的响应，那么任何模型都无法唯一确定材料属性。这时候合理的模型应该保留多个可能性，并表达不确定性。

---

### 实验三：Transformer 能否处理物理连接结构的变化？

当前粗动力学模型主要采用固定网格及起点编码。

接下来需要比较：

```text
模型 A：初始编码固定，持续推演

模型 B：每步重新编码物元图

模型 C：仅在断裂、碰撞时重新编码

模型 D：Transformer 持续更新隐藏状态

模型 E：Transformer + 动态物元图
```

重点测试：

- 第一次断裂之前的精度。
- 第一次断裂时的精度。
- 断裂之后 4、8、16 步的精度。
- 新连接与失效连接是否被正确处理。
- 误差是否会随着拓扑变化突然放大。

我认为，真正体现 Transformer 价值的测试场景，很可能是包含连续多个物理事件、历史效应和结构变化的场景。

当前相对规则的拉伸试验，可以作为第一步，但不足以回答全部问题。

---

### 实验四：Transformer 能否提前分配精算资源？

比较以下几个策略。

| 策略 | 决策依据 |
|---|---|
| 高应变 | 当前的物理风险 |
| 当前 Router | 当前粗模型隐藏状态 |
| 历史 Transformer | 最近多个时刻的状态 |
| 预测 Transformer | 未来若干步的事件与误差收益预测 |
| Oracle | 事后真实计算收益 |

除了保持当前的固定预算，还可以研究跨时间分配预算。

举个例子，假设总共有 100 份计算资源。

```text
普通分配：

T1  10
T2  10
T3  10
T4  10
T5  10
T6  10
T7  10
T8  10
T9  10
T10 10
```

预测式分配可能是：

```text
T1   2
T2   2
T3   3
T4   8
T5  25    即将碰撞
T6  30    正在破碎
T7  15    碎片相互碰撞
T8   8
T9   4
T10  3
```

总计算预算仍然是 100。

但资源集中在真正复杂的物理时刻。

这种能力对于未来大规模三维世界模拟可能非常有价值。

---

### 实验五：统一的物理 Transformer 能否跨物体迁移？

这是与最终目标联系最直接的一项实验。

训练阶段提供：

```text
玻璃板
玻璃杯
陶瓷碗
金属杆
弹簧
铰链
```

然后测试从未见过的组合：

```text
带金属把手的玻璃杯

带玻璃面板的铰链门

通过弹簧连接的玻璃结构

部分金属、部分陶瓷的复合物体
```

如果模型能够利用已经学过的局部物理规律和结构关系，在未见过的组合上进行合理预测，就说明它开始具有一定的组合泛化能力。

这比单纯把已有玻璃板的预测分数从 `0.91` 提高到 `0.93` 更接近物理基础模型的研究目标。

---

## 十二、三种架构最终应该如何选择？

我将三种方案放在一起比较。

| 维度 | 方案一：GNN + 时间 Transformer | 方案二：统一时空 Transformer | 方案三：分层多尺度 Transformer |
|---|---|---|---|
| 空间关系 | GNN | 空间注意力 | 局部 GNN + 多尺度表示 |
| 时间关系 | Transformer | 联合时空注意力 | 粗尺度时空 Transformer |
| 局部物理精度 | 较容易保留 | 依赖训练和结构设计 | 可以单独增强 |
| 长距离交互 | 受空间编码限制 | 表达路径直接 | 通过高层结构交换信息 |
| 计算成本 | 中等 | 稠密实现非常高 | 有机会按需要分配 |
| 动态拓扑 | 可以支持 | 需要设计关系与掩码 | 可以分层处理 |
| 与现有 P2 兼容性 | 高 | 较低 | 高 |
| 工程复杂度 | 较低 | 高 | 很高 |
| 百万物元扩展潜力 | 取决于时空压缩 | 需要大幅稀疏化 | 值得重点验证 |
| 建议定位 | 首轮验证 | 对照与前沿探索 | 长期整体架构目标 |

我的建议是：

#### 近期从方案一开始

利用现有 P2 的 100 个粗物元和隐藏状态，接入时间 Transformer。

先回答它能否真正利用历史、降低长程误差、推断隐藏物理信息。

#### 中期逐渐引入方案二的时空注意力

增加物元之间跨时间、跨区域的直接关联，同时限制注意力的物理作用范围。

重点研究动态连接、碰撞和断裂后的世界状态演化。

#### 长期以方案三为目标

建立一个由多尺度表示、时空 Transformer、局部图网络、独立物理约束和 Observer 共同组成的系统。

---

## 十三、我对这个项目最终方向的理解

我认为，你现在的项目实际上存在三种层次不同的研究目标。

### 第一个层次，训练物理代理模型

```python
future_state = neural_network(current_state)
```

希望神经网络能够以较低成本近似某个具体物理仿真器的结果。

目前 P1 和 P2 已经在这个层次取得了一些有效成果。

### 第二个层次，训练可泛化的物理世界模型

```python
future_world = world_model(
    world_graph,
    history,
    action,
    delta_time
)
```

希望模型能够理解不同物体的结构、历史与相互作用，面对没有见过的物理组合仍然能够进行推演。

Transformer 在这个层次可能承担非常重要的作用。

### 第三个层次，训练具有物理认知能力的智能系统

```python
belief = observer.infer(
    incomplete_observations,
    world_knowledge
)

possible_futures = world_model.imagine(
    belief,
    possible_actions
)

next_action = planner.choose(
    possible_futures
)
```

在这个层次，系统可以：

- 根据外部观测推断隐藏结构。
- 判断自己还缺少哪些物理信息。
- 主动选择观察方式与试探动作。
- 推演不同干预条件下的未来。
- 根据真实反馈持续更新内部世界。

这才进一步接近 SE 提出的以观察者为核心的物元世界模型。

**我认为最值得探索的最终形态，是让 Transformer 学习一个可以持续更新、能够接受外部干预、具有多尺度物理结构的世界内部状态。**

其中，显式物元图负责保存可以检查和修改的物理结构，Transformer 负责学习跨越时间与尺度的状态演化，局部图神经网络负责精细交互，物理程序负责约束和验证，Observer 负责持续地将模型与真实世界连接起来。

如果这条路线能够走通，那么未来输入给模型的可以是一段现实世界的观测，输出则可以是一份**能够持续运行、接受修改、进行反事实推演、并且保留内部物理结构的数字世界**。

这比单独生成一段视觉上符合物理直觉的视频，提供了更多可控制、可验证和可复用的能力。
