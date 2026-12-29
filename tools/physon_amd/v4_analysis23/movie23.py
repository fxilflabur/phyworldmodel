"""Export an offline silent film of measured particle trajectories; no synthesized or interpolated steps."""
import json,subprocess,sys,os,hashlib
from pathlib import Path
from browser_test import chromium,sync_playwright

FPS=24
# task, example, comparator, frame start and end, seconds, chapter, explanation, endpoint, error coloring
SCENES=[
 ("glass",2,0,0,0,4,"01   旧伤留在哪里","合成栈道板先受撞击，移开石块后继续计算至第 101,000 步。","板体已经静置，外形与新板几乎重合。左侧仍有 203 条结构连接处于断开状态。",False),
 ("glass",2,0,0,600,14,"01   用同样的石块再次撞击","相同初速、落点和高度 5.5。加载后的时钟从零开始，两侧在第 154 步首次接触。","曲线显示整个回放中的新增断键。已断开的旧键不会重新传力。",False),
 ("glass",2,0,600,600,4,"01   旧伤板多断了 187 条键","600 步后，旧伤板新增 296 条，完好板新增 109 条。","两板的外层新增断键分别为 52 条和 0 条。计数只包括目标板的结构连接，不能等同于真实玻璃裂纹条数。",False),
 ("glass",2,1,0,600,9,"02   只改变连接状态","两侧都用新板的初始坐标和零速度。左侧只移植 203 条旧断键。","这个对照逐键重现了旧伤板的 296 次新增断裂，首断时间也相同。因果结论限于这个合成案例。",False),
 ("world",2,0,0,40,8,"03   旧伤预测对了，轨迹仍可能偏离","第 80 步保存并恢复运动和连接状态，随后施加扭转及复合载荷。","这是展示集中的退化样例。两种处理的初始位置与速度一致，参考轨迹独立计算。",False),
 ("world",2,0,40,40,5,"03   同一试件的逐点位置误差","右侧两栏按各自与物理参考的距离分色。红色代表偏差至少 0.03 格。","此例旧断键的 7 个位置均预测正确。保留旧伤后的平均位置误差却比恢复旧断键高 38.18%。",True),
 ("events",0,0,0,40,8,"04   识别第二次扰动","展示轨迹在第 8 和 60 步受扰。模型只根据交错到达的相机观测判断。","FT21 在第 20 与 68 步分别报警。第 96 步停止观测，随后自主推演至第 160 步。",False),
 ("breaks",2,0,0,40,8,"05   断在什么位置，发生在哪一步","切口后的加长试件。第 96 步后，位置相同且首断时刻相差不超过 4 步才算命中。","这一展示样例有 12 次新增事件。联合基线命中 12 次，时间修正后命中 11 次。",False),
 ("breaks",2,0,40,40,5,"05   时间修正未达到预定目标","首轮正式面板含 256 个未见长度的切口家族。以下三维画面是一例退化样本。","整体时空 F1 从 0.6949 到 0.6985，差值区间跨零。首轮保留 FT19R 与 FT20-V 联合基线。",False)
]


def render(path,out):
    log=[]
    assert not out.exists()
    with sync_playwright() as p:
        browser=chromium(p)
        page=browser.new_page(viewport=dict(width=1600,height=900),offline=True,device_scale_factor=1)
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(path.resolve().as_uri(),wait_until="load")
        page.evaluate("() => {lab.film();document.fonts.ready}")
        page.add_style_tag(content="""
          .film .page {width:1490px}
          .film .pane canvas {height:452px}
          .film .headline {position:relative}
          .film .headline:after{content:'PHYSON    FT21–23   /   合成物理实验';position:absolute;right:0;top:38px;color:#53686c;font:16px Consolas,'Microsoft YaHei',sans-serif}
          .film .story {padding:24px 0 0;align-items:baseline}
          .film .story strong {font-size:16px;font-weight:600}
          .film .story p {font-size:22px}
          .film .stageTop {min-height:53px}
          .film .signalHead {padding-bottom:0}
          .film #bandLegend {font-size:15px!important}
          .film .stage:has(#bandLegend:not([hidden])) .pane canvas {height:410px}
          .film #eventNote{font-size:17px}
          .film .headline p {font-size:20px}
          .film .headline h1 {letter-spacing:0;font-size:37px}
          .film .stage {border-radius:13px}
          .film .stageTop:after {font-size:19px;font-weight:600}
        """)
        cmd=["ffmpeg","-v","error","-nostdin","-n","-f","image2pipe","-framerate",str(FPS),"-vcodec","png","-i","pipe:0",
             "-an","-c:v","libx264","-preset","medium","-threads","6","-crf","16","-pix_fmt","yuv420p","-g","48","-movflags","+faststart",str(out)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        total=0
        try:
            for scene,(task,idx,compare,start,stop,seconds,title,lead,copy,errors_on) in enumerate(SCENES):
                print("SCENE",scene,title,total,flush=True)
                bottom=page.evaluate("""a=>{
                  lab.select(a.task,a.idx,a.compare,a.start);
                  if(a.errors_on)document.querySelector('#error').click();
                  document.querySelector('#title').textContent=a.title;
                  document.querySelector('#lead').textContent=a.lead;
                  document.querySelector('#callout').textContent='实测回放';
                  document.querySelector('#verdict').textContent=a.copy;
                  return document.querySelector('.story').getBoundingClientRect().bottom
                }""",locals_for(task,idx,compare,start,title,lead,copy,errors_on))
                assert bottom<=898,bottom
                seq=[]
                prev=None
                for j in range(seconds*FPS):
                    frame=round(start+(stop-start)*j/(seconds*FPS-1))
                    if frame!=prev:
                        page.evaluate("j=>lab.setFrame(j,true)",frame)
                        image=page.screenshot(type="png",animations="disabled")
                    proc.stdin.write(image)
                    seq.append(frame)
                    prev=frame
                    total+=1
                assert not errors,errors
                log.append(dict(task=task,index=idx,compare=compare,frames=seq,title=title,window_bottom=bottom))
        finally:
            proc.stdin.close()
            rc=proc.wait()
            browser.close()
        if rc:
            raise RuntimeError(rc)
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_streams","-of","json",str(out)]))["streams"]
    assert len(stream)==1 and int(stream[0]["nb_read_frames"])==total
    assert stream[0]["r_frame_rate"]=="24/1" and stream[0]["width"]==1600 and stream[0]["height"]==900
    receipt=dict(frames=total,seconds=total/FPS,scenes=log,sha=hashlib.sha256(out.read_bytes()).hexdigest(),errors=errors)
    out.with_suffix(".json").write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding="utf8")
    print("PASS",receipt["sha"],total,total/FPS,flush=True)


def locals_for(task,idx,compare,start,title,lead,copy,errors_on):
    return dict(task=task,idx=idx,compare=compare,start=start,title=title,lead=lead,copy=copy,errors_on=errors_on)


if __name__=="__main__":
    render(Path(sys.argv[1]),Path(sys.argv[2]))
