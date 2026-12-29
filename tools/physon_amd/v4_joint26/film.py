"""Compose synchronous, silent research playback from the four actual offline viewers."""
from pathlib import Path
import argparse,base64,hashlib,json,subprocess,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v4_analysis23"))
from browser_test import chromium,sync_playwright

FPS=20
NAME="FT24-26-research"
LABS={"FT24":"ft24/FT24-lab.html","FT25":"ft25/FT25-lab.html","M":"ft25/FT25M-bridge.html","FT26":"ft26/FT26-lab.html"}
IDS={"FT24":["plot0","plot1","plot2"],"FT25":["space0","space1","space2"],
     "M":["plotB","plotM","plotR"],"FT26":["truth","forecast"]}
scenes=[
 ("FT24","tie",12,"FT24   /   01","只换编号，旧模型对内核的判断就变了",
  "两种材料硬度相同、韧性不同。把 A 与 B 交换行号，表面图像和材质都不变。",
  ["合成参考","按硬度排序的旧反演","FT24R  ·  集合与残差校正"],
  ["对照的最大份额变化 · 展示例","FT24R 的最大份额变化","FT24R 的首断记录变化"],
  ["{delta} 个百分点","0.00 个百分点","0 条"],
  "同硬度展示组 2624 · 内核 Ⅱ。白圈标出对照变化最大的点，颜色始终对应原材料。"),
 ("FT24","trio",10,"FT24   /   02","从同样的外壳辨别不同内核",
  "用三向无损探测的四次 RGB-D 观测反演内核，再连续推演撞击、扭转和复合加载。",
  ["合成参考","有材料编号的 Transformer","FT24R  ·  二次校正"],
  ["首轮组成误差降低","首轮位置误差降低","FT24R 相对等容量对照"],
  ["63.22%","40.69%","位置误差低 17.37%"],
  "下方为正式统计。前两项比较同缺键图的均匀组成，256 家族。第三项在 128 个新家族上独立比较。"),
 ("FT24","long",11,"FT24   /   03","材料数量和试件长度同时变化",
  "训练只见二、三材料。在四材料加长试件上，二十四种编号都从图像重新计算。",
  ["合成参考","有编号的对照","FT24R  ·  无材料编号"],
  ["首轮位置误差降低","FT24R 相对首轮降低","接入 FT25M 后保留的改善"],
  ["49.38%","14.91%","4.15%"],
  "三次比较使用独立面板。第一项以均匀组成为基线。三材料接入细分后只改善 1.38%，未达到预设目标。"),
 ("FT25","long",10,"FT25   /   04","在受损之后才增加网格分辨率",
  "第 80 步保留粗网格预测的损伤。用十个历史时刻估计细状态，再施加同样的两次动作。",
  ["从头计算的细网格参考","显式重演最后 16 步","FT25  ·  时序 Transformer"],
  ["基础尺寸相对短重演改善","加长尺寸相对短重演改善","加长误差 / 全程细网格预测"],
  ["49.77%","48.63%","2.99 倍"],
  "加长组中位个例，暖色表示位置误差较大。切换时约束质量、动量和动能，位置与弹性储能仍有变化。"),
 ("M","long",10,"FT25M  /   05","把材料信念带到更细的网格",
  "用首轮集合模型存档和九帧旧轨迹接续。中、右两列分别由原顺序与反序输入独立计算。",
  ["显式守恒插值","FT25M  ·  原编号","FT25M  ·  换编号后重算"],
  ["加长目标物元数","四材料相对短重演改善","原 FT25M 换编号检查"],
  ["200 → 488","44.19%","1,024 组一致"],
  "原 FT25M 仅接入 FT24 首轮后验。FT24R 联测另有速度超限，独立的两段求和验证已修正。"),
 ("FT26","hit",9,"FT26   /   06","预测裂在哪里，也预测什么时候断",
  "展示试件 41 的自由演化。施力选择器挑中了更符合后续断裂的 H3 历史。",
  ["合成参考","FT26R  ·  选中 H3"],
  ["本例真实新断裂","最高概率 H1 命中","施力选择 H3 命中"],
  ["23 条","12 条","22 条"],
  "本例展示一次正确的分支选择。FT26 首轮未见加长切口组的断裂时空 F1 由 0.71707 升到 0.77827。"),
 ("FT26","miss",10,"FT26   /   07","观测拟合得好，仍可能选错未来",
  "展示试件 56 的自由演化。H0 更贴合早期表面运动，却遗漏了后续断裂。",
  ["合成参考","FT26R  ·  选中 H0"],
  ["本例真实新断裂","选中的 H0 命中","另一路 H1 命中"],
  ["5 条","2 条","4 条"],
  "FT26S 改善了逐键概率校准。施力与支撑风险仍需分别验收。以上均为合成网格实验。")
]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize(page,folder,rec):
    tag,key,duration,intro,title,note,labels,captions,values,footer=rec
    page.goto((folder/LABS[tag]).as_uri())
    if tag=="FT24":
        page.evaluate("k=>lab24.show(k,1)",key)
        if key=="tie": page.evaluate("()=>lab24.goto(0)")
    elif tag=="FT25":
        page.select_option("#shape","long")
        page.click("#err")
        assert page.input_value("#method1")=="C" and page.input_value("#method2")=="D"
    elif tag=="M":
        page.select_option("#mode","long")
    else:
        page.click('#cases button[data-k="'+("0" if key=="hit" else "1")+'"]')
        page.click('#actions button[data-k="free"]')
        assert page.input_value("#branches")=="decision"
    start=80 if tag in ("M","FT25") else 0
    cfg=dict(canvas=IDS[tag],intro=intro,title=title,note=note,labels=labels,captions=captions,
             values=values,footer=footer,action="free" if tag=="FT26" else "loaded",start=start,
             ticks=[] if tag=="FT26" else [80,112])
    page.evaluate((HERE/"film.js").read_text(encoding="utf8"),cfg)
    return start


FRAME="""([tag,key,step,t,time,total])=>{
  const f=(step-(tag==='M'||tag==='FT25'?80:0))/4;
  let order='';
  const angle=-.64+.49*t;
  const elevation=.32+.06*Math.sin(t*Math.PI);
  if(tag==='FT24'){
    if(key==='tie'&&t>=.19&&lab24.status().index===0) lab24.goto(1);
    lab24.position(f,angle,elevation,1);
    order=lab24.status().order.map(x=>String.fromCharCode(65+x)).join(' ')
  }else{
    frame=f; yaw=angle; pitch=elevation;
    if(tag==='FT26') refresh(); else draw()
  }
  return window.composeFrame(step,f/(tag==='M'||tag==='FT25'?20:40),time,total,order);
}"""


def render(folder,preview=False):
    folder=folder.resolve()
    frames=sum(s[2] for s in scenes)*FPS
    out=folder/(NAME+".mp4")
    if preview:
        (folder/"film-qa").mkdir(exist_ok=True)
    elif out.exists():
        raise FileExistsError(out)
    failures=[]
    pipe=None
    data=[]
    with sync_playwright() as p:
        browser=chromium(p)
        page=browser.new_page(viewport={"width":1600,"height":960},device_scale_factor=1.25,locale="zh-CN",offline=True)
        page.on("pageerror",lambda e:failures.append(str(e)))
        page.on("request",lambda r:failures.append(r.url[:80]) if r.url.startswith(("http:","https:")) else None)
        if not preview:
            pipe=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-n","-f","image2pipe","-framerate",str(FPS),
                  "-vcodec","mjpeg","-i","pipe:0","-map","0:v","-an","-c:v","libx264","-preset","fast","-threads","5",
                  "-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(out)],stdin=subprocess.PIPE)
        index=0
        try:
            for i,rec in enumerate(scenes):
                tag,key,dur=rec[:3]
                start=initialize(page,folder,rec)
                count=dur*FPS
                times=[]
                for j in range(count):
                    t=j/(count-1)
                    q=min(1.,max(0.,(t-(.24 if key=="tie" else .08))/(.66 if key=="tie" else .82)))
                    step=start+round(q*(160-start)/4)*4
                    times.append(step)
                    if preview and j not in (0,count//2,count-1):continue
                    sec=(index+j)//FPS
                    clock=f"{sec//60:02d}:{sec%60:02d} / 01:12"
                    buf=base64.b64decode(page.evaluate(FRAME,[tag,key,step,t,clock,(index+j+1)/frames]))
                    assert not failures,failures
                    if preview:
                        (folder/"film-qa"/f"s{i+1}-{j:03d}.jpg").write_bytes(buf)
                    else:
                        pipe.stdin.write(buf)
                assert sorted(set(times))==list(range(start,161,4))
                index+=count
                data.append(dict(lab=LABS[tag],sha=sha(folder/LABS[tag]),key=key,frames=times))
                print("FILM",i+1,index,frames,tag,key,flush=True)
        finally:
            browser.close()
            if pipe is not None:
                pipe.stdin.close()
                if pipe.wait()!=0: raise RuntimeError("Encoder failure")
    if not preview:
        stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json","-count_frames",str(out)]))["streams"]
        assert len(stream)==1 and int(stream[0]["nb_read_frames"])==frames
        assert stream[0]["codec_name"]=="h264" and stream[0]["width"]==1600 and stream[0]["height"]==900
        info=dict(sha=sha(out),fps=FPS,frames=frames,seconds=frames/FPS,views=data)
        out.with_suffix(".json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8",newline="\n")
        print("PASS",frames,info["sha"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--preview",action="store_true")
    args=p.parse_args()
    render(args.folder,args.preview)
