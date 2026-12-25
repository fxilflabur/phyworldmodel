"""Frozen human-authored briefs. No calls to generative services inside the engine."""
import json,hashlib,re,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def h(o):return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def put(f,o):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('x',encoding='utf8')as g:json.dump(o,g,ensure_ascii=False,indent=2,allow_nan=False)
# Different authored bills of materials, cargo profiles, body spans, axle distances,
# properties and obstacle layouts. Each source keeps all of its own derived edits.
# name, length, width, wheelbase, mass, load, box span, travel, lid kg, pattern, mount, color, brake onset.
DATA=[
 ('潮港 04',3.60,1.65,2.23,880,64,1.54,.68,14,'arch','fixed','teal',.82),
 ('邮运短驳',3.32,1.51,2.08,725,38,1.35,.54,10,'step','fixed','red',.73),
 ('冷链保温车',3.76,1.68,2.42,960,84,1.60,.71,18,'wall','fixed','ivory',.96),
 ('港区工具车',3.56,1.62,2.16,820,52,1.56,.61,12,'gate','fixed','teal',.78),
 ('长轴电瓶车',3.95,1.72,2.68,1020,96,1.73,.80,19,'rib','fixed','blue',.89),
 ('医疗转运车',3.39,1.53,2.14,794,40,1.45,.64,11,'tower','fixed','ivory',.72),
 ('摄影器材车',3.50,1.56,2.19,812,47,1.48,.58,13,'wall','rail','blue',.76),
 ('地勤牵引车',3.88,1.78,2.41,1030,108,1.64,.72,19,'arch','fixed','amber',.86),
 ('维修小车',3.26,1.48,2.02,730,59,1.32,.50,10,'rib','rail','red',.85),
 ('物料巡检车',3.66,1.64,2.38,901,77,1.57,.69,15,'step','fixed','teal',.91),
 ('样品运输车',3.45,1.58,2.18,800,34,1.47,.55,12,'gate','rail','ivory',.88),
 ('机库工具拖车',3.81,1.74,2.47,995,105,1.67,.79,17,'rib','rail','teal',.71),
 ('短轴纸箱车',3.30,1.60,2.04,770,51,1.40,.65,14,'arch','fixed','amber',.78),
 ('木件运输车',3.68,1.69,2.29,920,70,1.55,.67,15,'tower','rail','red',.82),
 ('夜班物资车',3.42,1.55,2.15,790,42,1.43,.59,11,'gate','fixed','blue',.92),
 ('展具装卸车',3.91,1.73,2.54,1050,110,1.81,.86,20,'step','rail','ivory',.79),
 ('园艺巡回车',3.36,1.54,2.03,795,55,1.40,.60,12,'arch','fixed','teal',.69),
 ('机电配件车',3.84,1.64,2.33,982,88,1.69,.70,17,'gate','rail','blue',.74),
 ('消防器具车',3.73,1.79,2.44,970,98,1.62,.78,16,'wall','fixed','red',.83),
 ('清扫维护车',3.29,1.49,2.01,736,36,1.36,.50,11,'step','rail','amber',.90),
 ('重载货运车',4.06,1.82,2.73,1120,128,1.82,.85,21,'tower','fixed','blue',.93)]
COL={'teal':'青绿色','blue':'靛蓝色','red':'红色','amber':'琥珀色','ivory':'米白色'}
PAT={'step':'阶梯','arch':'拱形','wall':'矩形墙','gate':'门形','tower':'高塔','rib':'高低交错'}
FIELDS='length width wheelbase mass cargo chest stroke lid layout mount color brake'.split()
def human(i):return dict(zip(FIELDS,DATA[i][1:]))
def brief(i):
    n,L,W,B,M,C,S,R,H,pat,mount,color,t=DATA[i]
    mounting='刚性固定在底板上' if mount=='fixed'else '可以沿车长方向滑动'
    return (f'在海港仓库外的道路上，放一辆{COL[color]}的无人工业运输车。车长 {L} 米、车宽 {W} 米、轴距 {B} 米，底盘质量 {M} 千克。'
        f'车上安装一个长 {S} 米的工具箱。箱内 {C} 千克配重{mounting}，预留导轨总行程 {R} 米。'
        f'铰接金属箱盖重 {H} 千克，初始锁住。小车先行驶，在第 {t} 秒开始制动，然后再次加速，撞向按{PAT[pat]}排列、有预制接缝的木箱堆。')
EDIT=['在车后方增加一个跟随镜头，保留原来的镜头。','只把工具箱盖的漆改成黄色，不改材质物性。','将箱内的固定配重改为沿纵向滑轨运动，质量不变。','从第 2 秒开始解除盖板锁扣，其余控制保持不变。','恢复最初版本，再增加一个俯视镜头。']
OPS=[('add_rear',0),('paint_lid_yellow',0),('use_rail',0),('unlatch',2),('restore_initial_and_top',0)]
def edit(s):
    if '最初' in s and '俯视'in s:return OPS[4]
    if '镜头'in s and '车后'in s:return OPS[0]
    if '箱盖'in s and '黄'in s:return OPS[1]
    if '配重'in s and '滑轨'in s:return OPS[2]
    if '锁扣'in s:return ('unlatch',float(re.search(r'(\d+(?:\.\d+)?)\s*秒',s)[1]))
    raise ValueError('edit unsupported')
def rule(text):
    # Parse semantically labelled fields; do not look up a case or its target trajectory.
    obj={}
    for k,caption in zip(['length','width','wheelbase','mass','chest','cargo','stroke','lid','brake'],['车长','车宽','轴距','底盘质量','安装一个长','箱内','总行程','箱盖重','第']):
        q=re.search(caption+r'\s*([0-9.]+)',text)
        if not q:raise ValueError(caption)
        obj[k]=float(q[1])
    obj.update(color=next(k for k,v in COL.items() if v in text),layout=next(k for k,v in PAT.items()if v+'排列'in text),mount='rail'if '可以沿车长'in text else'fixed')
    return obj
def freeze():
    n=[dict(source=i,name=d[0],description=brief(i),manual=human(i),contrast=('master'if not i else ['rail','latch','seam','brake'][(i-1)//5]),negative='paint'if i%2 else'camera')for i,d in enumerate(DATA)]
    assert len({h(a['manual'])for a in n})==21
    assert all(rule(x['description'])==x['manual'] for x in n)
    assert [edit(s)for s in EDIT]==OPS
    put(ROOT/'cases/manifest.json',dict(sources=n,edits=EDIT,render_selection=[3,13],no_replacement=True,scope='one vehicle family, 20 authored assemblies, 6 barrier layouts',code=sha(__file__)))
if __name__=='__main__':freeze()
