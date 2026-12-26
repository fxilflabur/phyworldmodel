# Physon-AMD v0.3 · P1 冻结协议：精细断裂双流物理根治（P1-A）与 Event Transformer 防塌缩重造（P1-B）

- **运行号**：`physon-amd-v03-p1-20261225`
- **冻结时间（UTC）**：`2026-12-25T14:55:00Z`
- **上游依据**：
  - [Physon-AMD进度报告-v0.2复核与改进路线.md](Physon-AMD进度报告-v0.2复核与改进路线.md)（§5 #1/#2/#5/#6/#10 架构缺口、§6 事件模型三因叠加塌缩、§7 P1 任务表）
  - [Physon-AMD-v0.3-P0验收报告.md](Physon-AMD-v0.3-P0验收报告.md)（`RELEASE_TO_P1`，揭示 `L2_EdgeMLP = 0.5672` 领先原 `L4_FineQKV = 0.4100` 的根因在于 `0.5*(h_u+h_v)` 丢弃逐边端点差分，而 `L4 > L3 (+0.0501)` 证实邻域 QKV 应力重分布信号真实存在）
- **数据底座**：完全复用已过零泄漏审计的 1,024 场景 `data_v4`（`train 0..715` / `val 716..869` / `test 870..1023`）及 32 对同几何异材质对照集 `data_v4_paired_mat`（位于 `/mnt/sfs_turbo/explorations/projects/world-model/amd_v03_p0/`）。
- **预算与只读边界**：严格 **`0 Astra`**；P0 与 v0.1/v0.2 所有文件与结果保持只读零改动。

---

## 1. P1-A：精细断裂双流架构 + 物理根治（5 种子 `42..46` × 6 臂）

### 1.1 输入与输出修复（逐条对应复核 §5 #1, #2, #5, #6, #10 与 P0 根因）

1. **剥离绝对坐标 + 严格因果速度 + 精确 $D_4$ 8 重二面体群等变增强（§5 #10 + 因果审计修复）**：
   - 修复原 v0.1/v0.2 (`v2_common.py#L43`) 遗留的中心差分速度 `vel[t]=(P[t+1]-P[t-1])/0.24` 前瞻 1 步漏洞，全部改为**严格因果后向差分 `vel[t]=(P[t]-P[t-1])/0.12`**（全部输入严格仅依赖 $\tau \le t$，并以“未来帧置 `NaN` 零变化”断言验证）；
   - 所有 P1 物理臂均剥离节点坐标 `(npos_x, npos_y)`，节点仅输入 6 维物理特征 `[vel_x/5, vel_y/5, node_dmg, node_dmg_rate4, node_speed, node_broken_frac]`；
   - 训练期在 GPU 上零拷贝在线施加精确 $D_4$ 群变换（4 旋转 × 2 镜像 = 8 组精确网格节点/边置换，同步旋转 2D 节点速度与边向列双角 `(\cos 2\theta, \sin 2\theta)`，其余标量边特征严格不变）。
2. **外部加载事件通道 `E_t` + 多步损伤/应变速率材质信念更新（§5 #1, #2）**：
   - 20 维逐边特征 = P0 原 6 维 `[active, cur_l/rest, stretch*5, D[t], rest/2.6, base_logit]` + **14 维因果物理增量**：
     - 材质信念更新：`d_rate4 = (D[t]-D[t-4])*5`、`d_rate1 = (D[t]-D[t-1])*10`、`st_rate4 = (stretch[t]-stretch[t-4])*5`、`st_rate1 = (stretch[t]-stretch[t-1])*10`、`st_max = max_{τ≤t} stretch[τ]*5`；
     - 精确键轴运动学：`v_open = ((vel_v-vel_u)·u_hat)/5`（定向张开速率）、`v_shear = |(vel_v-vel_u)×u_hat|/5`；
     - 已知外部伺服加载 `E_t`：`eps_proj = (u_hat^T ε_now A u_hat)*10`、`deps_proj = (u_hat^T Δε_4 A u_hat)*10`、`phase_now`、`in_hold`、`strain_rate*10`；
     - 无向键向列方向：`cos2th = u_hat_x^2 - u_hat_y^2`、`sin2th = 2 u_hat_x u_hat_y`（严格对 `u↔v` 不变）。
3. **离散时间生存头 + 未加权 NLL + 结构耦合 `断裂 ⇒ 损伤=1`（§5 #5, #6）**：
   - 预测未来 4 个物理步 `k ∈ {1,2,3,4}` 的条件危险率 $h_k = \sigma(\text{base\_logit} - \ln 4 + \Delta_k)$，单调累积 4 步断裂概率 $p_{\text{any}} = 1 - \prod_{k=1}^4 (1 - h_k)$；
   - 损失采用**严格无加权离散时间生存精确 NLL**（彻底移除 `pos_weight=15/120` 畸变）；
   - 损伤头输出幸存增量门控 $g_{\text{surv}} \in (0, 1)$，由 $d_{\text{next}} = p_{\text{any}} \cdot 1.0 + (1 - p_{\text{any}})\cdot(d_{\text{now}} + (1-d_{\text{now}})g_{\text{surv}})$ 结构保证 $d_{\text{next}} \in [d_{\text{now}}, 1]$ 且 $p_{\text{any}} \to 1 \Rightarrow d_{\text{next}} \to 1$。

### 1.2 P1-A 六臂阶梯对照（同参数量级 ~165K–200K，5 种子 `42..46`）

| 臂名 | 架构与配置 | 消融目标 |
|---|---|---|
| `P1_L2_BaseRef` | P0 `L2_EdgeMLP` 原特征 + 离散生存头 + 无加权 NLL | 隔离“生存头 + 无加权 NLL + 耦合损伤”对校准与精度影响 |
| `P1_L2_PhysFeat` | 逐边残差 MLP（**零消息传递**）+ 全部 20 维 P1 物理特征 + 生存头 + $D_4$ | **P1 最强无图反稻草人基线** |
| `P1_Dual_MP` | 双流（逐边差分直连 + 2 层局部图 MP）+ 全部 P1 特征 + 生存头 + $D_4$ | 隔离双流结构下普通图消息传递增益 |
| **`P1_Dual_QKV`** | **双流（逐边差分直连 + 2 层 4 头 Edge-QKV）+ 全部 P1 特征 + 生存头 + $D_4$** | **P1-A 旗舰候选主干** |
| `P1_Dual_QKV_NoD4` | 同 `P1_Dual_QKV` 但关闭 $D_4$ 等变增强 | 精确隔离 $D_4$ 增强净收益 |
| `P1_Oracle_DualQKV` | `P1_Dual_QKV` + 真实隐藏 `[b_crit*10, (stretch-b_crit)*10, b_stiff]` | 标定完整物理特征下的真实不可约误差地板 |

- **测试口径**：与 P0 完全一致的 **1,232 个 `(scene, t)` 簇**（`3,481,234` 中心活动键），并与 P0 冠军 `L2_EdgeMLP_AllFeat` 做 **10,000 次严格成对 Cluster Bootstrap 95% CI**；同步汇报 **PR AUC、Val-cal F1、Raw NLL / Val-cal NLL、Raw ECE / Val-cal ECE、离散生存 C-index、损伤 MAE、耦合违例率**，以及 **32 对同几何异材质对照集（`data_v4_paired_mat`）上的在线材质信念分叉相关性 `Corr(p_A - p_B, y_A - y_B)`**。

---

## 2. P1-B：Event Transformer v0.3 防塌缩重造（5 种子 `42..46` × 5 臂）

- **数据集**：全部 1,024 个无泄漏 `data_v4` 场景（`train 716 / val 154 / test 154`），每场景 64 步转移，前 16 步为上下文、后 48 步为开环推演（Near `1–16` / Mid `17–32` / Far `33–48`，并按真实 `ramp_time` 分拆 Ramp 段与 Hold 段）。
- **核心纠偏（逐条对应复核 §6）**：
  1. 显式注入 9 维已知外部时钟与加载相位 `clock_tok[t]`（`t/64`、`phase`、`in_hold`、`time_since_ramp`、`strain_rate*10`、4 维加载模式 one-hot）；
  2. 阶段平衡分类损失（按训练集的斜坡/保持段逆频率加权，消除多数类压制）；
  3. 独立断键计数率目标 `log1p(nbreak)/5` 与**存在掩码分离空间位置载荷**（仅在 `nbreak > 0` 步计算中心化坐标 `(cx, cy)` L1 损失，彻底消除“无事件”与“原点事件”混淆）；
  4. 对比 5 条清晰消融臂（每臂 5 种子 `42..46`，在 154 测试场景上做 10,000 次场景级成对 Bootstrap + 7,392 全位置 Teacher-Forced 评测）：
     - `E0_v02_SoftAR_NoClock`：原 v0.2 配方（无时钟 + 软 token 回灌 + 无平衡损失 + 未掩码原点）
     - `E1_Clock_SoftAR`：加时钟 + 阶段平衡损失 + 掩码载荷，保留软 token 回灌（隔离时钟与损失贡献）
     - `E2_Clock_HardAR`：同 `E1` + Straight-Through / argmax **硬 token 回灌**（隔离硬 token 贡献）
     - `E3_Clock_BlockNAR`：**块状非自回归（`block=8`，48 步仅 6 次跳步）** + 已知未来块时钟查询
     - `E4_Clock_FullNAR`：**单次整段非自回归（`block=48`，单前向输出全部 48 步）**

---

## 3. 事前固化门禁（`G-P1.1` – `G-P1.4`）

- **`G-P1.1` P1-A 精细断裂显著超越 P0 冠军并修正概率校准**：`P1_Dual_QKV` 在 1,232 簇 95% 成对 Bootstrap 下 PR AUC、Val-cal F1、Val-cal NLL 均严格优于 P0 冠军 `L2_EdgeMLP_AllFeat`（`0.5672 / 0.5538 / 0.02089`）；未校准 Raw NLL 严格低于 `L1`（`0.03572`）且 Raw ECE `< 0.005`；结构耦合违例率 `= 0.0`。
- **`G-P1.2` P1-A 双流图增益诚实裁决（信息性硬判据）**：如实记录 `P1_Dual_QKV - P1_L2_PhysFeat` 与 `P1_Dual_QKV - P1_Dual_MP` 的 1,232 簇 95% CI，决定 P2 主干；同时汇报 $D_4$ 消融、Oracle 上限及 32 对异材质信念追踪相关性。
- **`G-P1.3` P1-B Event Transformer 零塌缩通关**：`E2_Clock_HardAR` 或 `E3_Clock_BlockNAR` 实现 **5/5 种子零远段塌缩（`0/5`）**，远段 Acc 与宏平均 F1 在 154 场景 95% 成对 Bootstrap 下显著高于 `E0_v02_SoftAR_NoClock` 与持续性基线，7,392 全位置 Teacher-Forced 与计数率/掩码空间误差完整达标。
- **`G-P1.4` 8 卡效率与零 Astra**：55/55 个 GPU 任务通过 `lease.py` 动态并行零失败并全部归零释放，严格 **`0 Astra`**，离线 `verify_p1.py` 100% 通过。
