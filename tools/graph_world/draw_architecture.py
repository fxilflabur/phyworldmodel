from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


W, H = 2100, 1580
BG = (247, 249, 252)
im = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(im)
font_path = "C:/Windows/Fonts/msyh.ttc"
bold_path = "C:/Windows/Fonts/msyhbd.ttc"


def f(size, bold=False):
    return ImageFont.truetype(bold_path if bold else font_path, size)


def box(x, y, w, h, title, lines, fill=(255, 255, 255), outline=(50, 105, 190), dashed=False):
    d.rounded_rectangle((x, y, x + w, y + h), radius=16, fill=fill, outline=(225, 230, 240) if dashed else outline, width=2)
    if dashed:
        for xx in range(x + 8, x + w - 8, 24):
            d.line((xx, y, min(xx + 13, x + w), y), fill=outline, width=3)
            d.line((xx, y + h, min(xx + 13, x + w), y + h), fill=outline, width=3)
        for yy in range(y + 8, y + h - 8, 24):
            d.line((x, yy, x, min(yy + 13, y + h)), fill=outline, width=3)
            d.line((x + w, yy, x + w, min(yy + 13, y + h)), fill=outline, width=3)
    d.text((x + 20, y + 14), title, font=f(25, True), fill=(20, 35, 65))
    yy = y + 54
    for line in lines:
        d.text((x + 20, yy), line, font=f(20), fill=(45, 55, 70))
        yy += 30


def arrow(x1, y1, x2, y2, color=(60, 100, 150)):
    d.line((x1, y1, x2, y2), fill=color, width=4)
    if abs(x2 - x1) > abs(y2 - y1):
        s = 1 if x2 > x1 else -1
        d.polygon([(x2, y2), (x2 - 14 * s, y2 - 8), (x2 - 14 * s, y2 + 8)], fill=color)
    else:
        s = 1 if y2 > y1 else -1
        d.polygon([(x2, y2), (x2 - 8, y2 - 14 * s), (x2 + 8, y2 - 14 * s)], fill=color)


def dashed_line(x1, y1, x2, y2, color=(205, 120, 30)):
    n = max(abs(x2 - x1), abs(y2 - y1)) // 14
    for i in range(0, n, 2):
        t1, t2 = i / max(n, 1), min((i + 1) / max(n, 1), 1)
        d.line((x1 + (x2 - x1) * t1, y1 + (y2 - y1) * t1, x1 + (x2 - x1) * t2, y1 + (y2 - y1) * t2), fill=color, width=3)


def dashed_down(x, y1, y2):
    dashed_line(x, y1, x, y2)
    d.polygon([(x, y2 + 4), (x - 8, y2 - 8), (x + 8, y2 - 8)], fill=(205, 120, 30))


d.text((50, 26), "Physon 物元世界模型架构：当前训练版与完整扩展", font=f(38, True), fill=(20, 35, 65))
d.rectangle((1450, 42, 1480, 64), fill=(225, 238, 255), outline=(45, 105, 200), width=2)
d.text((1490, 40), "实线：当前训练版", font=f(19), fill=(40, 60, 90))
d.rectangle((1720, 42, 1750, 64), fill=(255, 244, 225), outline=(205, 120, 30), width=2)
d.text((1760, 40), "虚线：后续扩展", font=f(19), fill=(120, 70, 20))

# Four inputs
box(50, 115, 480, 195, "先验知识（离线 LLM 编译）", ["只给角色、材料先验、关节候选与置信度", "不输出坐标、不直接写连接边", "输出 Prior Pack（可版本化）"], fill=(241, 236, 255), outline=(110, 85, 170))
box(580, 115, 480, 195, "几何与物理（CV / Blender / 程序）", ["BALL / CAPSULE / PATCH / BLOCK", "位置、速度、质量、材料与连接参数", "仿真轨迹直接提供物理真值"], fill=(232, 246, 255), outline=(45, 115, 175))
box(1110, 115, 460, 195, "观察者尺度（用户/任务）", ["聚类映射 assignment 与尺度 K", "误差容差 tolerance", "标签按同一观察者尺度聚合"], fill=(235, 250, 240), outline=(60, 145, 90))
box(1620, 115, 430, 195, "外部条件", ["Action 驱动位移与外力", "目标时间 Δt 与外场", "硬约束与冻结掩码"], fill=(245, 245, 245), outline=(100, 110, 120))

for cx, tx in [(290, 650), (820, 850), (1340, 1050), (1835, 1250)]:
    arrow(cx, 310, cx, 355)
    d.line((cx, 355, tx, 355), fill=(60, 100, 150), width=3)

box(430, 355, 1240, 125, "程序化状态组装：G_t = (Physon 节点, PhysLink 边)", ["节点 21 维 + 边 9 维 + 全局 [Δt, K, tolerance] 3 维（全部程序生成）"], fill=(226, 240, 255), outline=(40, 100, 190))
arrow(1050, 480, 1050, 525)

# Core and baseline
box(340, 525, 1220, 320, "当前训练版世界模型：边属性消息传递 + 物理基线演化", [
    "节点编码器（区分观测状态与先验属性） + 边编码器（类型/刚度/阻尼/应变）",
    "2 轮向量邻接消息聚合（激活掩码） + GRUCell 更新（hidden=96，边隐=64）",
    "物理基线：p_base = p + v·Δt + action_delta，网络只学习残差与边应变",
    "训练：位置/速度/应变 Smooth L1（按 tolerance 加权），验证集选最佳权重",
    "输出维度：N=16 组槽位的下一位置、速度与边应变（激活掩码控制）",
], fill=(218, 236, 255), outline=(30, 95, 190))

box(1610, 525, 440, 320, "对照与消融（同接口）", [
    "Flat MLP：相同特征，无图消息结构",
    "P+：正常先验输入",
    "P0：隐藏先验角色与置信度",
    "P-：打乱先验模拟错误先验",
    "测试：ID / 未见尺度 K / 未见拓扑",
    "指标：位置/速度/应变 MAE、容差通过率",
], fill=(240, 248, 255), outline=(70, 120, 170))
arrow(1560, 680, 1610, 680)

arrow(950, 845, 950, 905)
box(430, 905, 1040, 110, "输出：下一状态 G_{t+Δt} 与候选事件", ["输出尺寸与当前观察者尺度一致；事件含类型、连续载荷与 scope 地址"], fill=(218, 242, 235), outline=(40, 135, 90))
arrow(950, 1015, 950, 1070)

box(430, 1070, 1040, 105, "外置状态库 + 物理/规则验收（提交或回滚）", ["已验收事实与预测分开；验收通过才成为下一 tick 的 G_t"], fill=(235, 248, 245), outline=(40, 125, 100))

# Feedback loop (left clear corridor)
d.line((430, 1122, 110, 1122), fill=(40, 125, 100), width=4)
d.line((110, 1122, 110, 417), fill=(40, 125, 100), width=4)
arrow(110, 417, 430, 417, color=(40, 125, 100))
d.text((55, 720), "验收后\n状态反馈", font=f(19), fill=(40, 125, 100))

# Output LLM on right
box(1600, 930, 450, 245, "输出 LLM（解释层，Silver）", [
    "读取程序算好的物理/指标摘要：",
    "误差、应变、事件与容差通过率",
    "生成中文报告与下一步建议",
    "不直接改写已验收物理状态",
], fill=(241, 236, 255), outline=(110, 85, 170))
arrow(1470, 1050, 1600, 1050, color=(110, 85, 170))

# Extensions with clean vertical bus (no diagonal lines)
dashed_line(950, 1175, 950, 1230)
dashed_line(360, 1230, 1760, 1230)
box(50, 1280, 620, 190, "扩展A：精细断裂 + 物理注意力", ["可断 PhysLink、力反对称、损伤单调", "风险/不确定性分配算力", "注意力不缩放真实物理力"], dashed=True, fill=(255, 247, 230), outline=(205, 120, 30))
box(740, 1280, 620, 190, "扩展B：多尺度界面与动态粗细化", ["halo 插值、力与能量同步、过渡带", "合并时损伤投影，防止断裂恢复", "空间活跃子图流式计算"], dashed=True, fill=(255, 247, 230), outline=(205, 120, 30))
box(1430, 1280, 620, 190, "扩展C：事件压缩 + 时序 Transformer", ["事件 token 作为长程记忆与地址", "预测 10～60 秒事件骨架", "再驱动局部物理模型执行到锚点"], dashed=True, fill=(255, 247, 230), outline=(205, 120, 30))
for cx in (360, 1050, 1740):
    dashed_down(cx, 1230, 1272)

out = Path(__file__).resolve().parents[2] / "docs" / "assets" / "physon_architecture_v1.png"
out.parent.mkdir(parents=True, exist_ok=True)
im.save(out)
print(out)
