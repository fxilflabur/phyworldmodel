"""Forward-only closed-loop response to evidence. JPEG is decoded before any learned input."""
from pathlib import Path
import hashlib
import json
import torch
import numpy as np
import core32 as C
from gate32 import W,S,R,digest,read
from trial7d import build
from camera9 import CameraFrame
from tracker9 import VideoInput,VisualTracker
from raster9 import captured
from optical9 import simulate
from quality9 import readings
from observer7 import prior_view
from pilot7 import elapsed,packets
from state8 import rollout
from confidence8 import evaluate
from revision8 import RevisedWorld,advance
from choose8r import existing,SW,check_parent,original_setting
from cases8r import MEDIA,PATHS,sealed,TEST,SPLITS
from world4 import strict
from paper import load


def networks(seed):
    q=check_parent()
    items={}
    for key in ("V","VD"):
        f=SW/f"models/cam{key}_{seed}.pt"
        assert digest(f)==q["weights"][f.name]
        net=VisualTracker()
        net.load_state_dict(C.pack(f),strict=True)
        items[key]=net.eval().requires_grad_(False).cuda()
    return items


def codec(frames):
    import cv2
    cv2.setNumThreads(1)
    output=[]
    written=0
    h=hashlib.sha256()
    for v in frames:
        decoded=[]
        for image in v.rgb.cpu().numpy():
            ok,arr=cv2.imencode(".jpg",image[...,::-1].copy(),[cv2.IMWRITE_JPEG_QUALITY,65])
            assert ok
            written+=arr.nbytes
            h.update(arr.tobytes())
            x=cv2.imdecode(arr,cv2.IMREAD_COLOR)
            assert x.shape==(512,512,3)
            decoded.append(x[...,::-1].copy())
        output.append(CameraFrame(v.frame,torch.from_numpy(np.stack(decoded)).to(v.rgb.device),v.depth))
    return output,written,h.hexdigest()


def optical(m,base,entry,view,images,tracker,cfg):
    w=RevisedWorld(m,base,entry,view,cfg,True)
    sensor=VideoInput(w.x,images[0],tracker,"VD")
    used=[]
    for item in images[1:]:
        w.advance(item.frame)
        p=sensor.packet(m,w.x,item)
        w.observe(p)
        used.append(p)
    w.advance(64)
    out=w.output()
    out.update(measurements=used)
    return out


def check_stream(d,y,seq):
    for p,(f,born,release) in zip(seq,y["transitions"]):
        q,pending,first=y["anchors"][f]
        assert not (release&~((p.known&~p.broken)|(q<.15))).any()
        assert not (pending&(first<=256)).any()
        assert not (p.broken&(first>4*f)).any()
    assert not (y["cause"]==3).any()


@torch.no_grad()
def compare(seed):
    assert not (R/"lock.json").exists()
    strict()
    m,base,paths=build(seed)
    cfg=read(R/"selected.json")["settings"]
    d=existing("dev")
    view=prior_view(d)
    seq=packets(m,d,True)
    y,t=elapsed(lambda:advance(m,base,paths["HR"],view,seq,cfg))
    check_stream(d,y,seq)
    frames,mask=captured(d["x"],2026129389)
    jpg,size,h=codec(frames)
    assert all(a.depth is b.depth for a,b in zip(frames,jpg))
    assert float((jpg[2].rgb.float()-frames[2].rgb.float()).abs().mean())>0
    nets=networks(seed)
    test,z=elapsed(lambda:optical(m,base,paths["HR"],view,frames,nets["VD"],cfg))
    check_stream(d,test,test["measurements"])
    comp,w=elapsed(lambda:simulate(m,base,paths["HR"],view,jpg,nets["VD"],"VD"))
    return dict(status="PASS",n=64,source="dev",timing=[t,z,w],latch=True,depth_equal=True,
                jpeg_bytes=size,code=h,work_units=192)


@torch.no_grad()
def score(job):
    from metrics7 import score as camera_metrics
    from gatewave import assignment
    strict()
    z=sealed()
    seed,batches=assignment(job)
    start=C.now()
    m,base,paths=build(seed)
    v=networks(seed)
    entry=paths["HR"]
    old=original_setting()
    new=z["policy"]
    rows=[]
    logs=[]
    setup=C.now()-start
    warm=0.
    labels=PATHS+MEDIA
    for no,b in enumerate(batches):
        g,offset=TEST[b]
        tic=C.now()
        d=load(g,offset)
        view=prior_view(d)
        ready=C.now()
        source={k:packets(m,d,k=="XB") for k in ("X","XB")}
        frames,visible=captured(d["x"],(2026129310+SPLITS.index(g))*1000+offset,g=="stress")
        captured_s=C.now()
        jpeg,length,sha=codec(frames)
        codec_s=C.now()
        out=dict(layout=d["mode"].cpu().numpy())
        if not no:
            tmp=advance(m,base,entry,view,source["XB"][:1],new,stop=37)
            del tmp
            warm=C.now()-codec_s
        shift=(seed-101+3*b)%len(labels)
        order=labels[shift:]+labels[:shift]
        if (seed+b)%2:
            order=order[::-1]
        perf={}
        for k in order:
            if k in MEDIA:
                if k=="VDR":
                    call=lambda:optical(m,base,entry,view,frames,v["VD"],new)
                else:
                    code=k.removeprefix("J")
                    series=jpeg if k.startswith("J") else frames
                    call=lambda:simulate(m,base,entry,view,series,v[code],code)
            else:
                mode,name=k.split("_")
                seq=source[mode]
                if name in ("HR","ENERGY"):
                    call=lambda:rollout(m,base,entry,view,seq,name,old)
                else:
                    call=lambda:advance(m,base,entry,view,seq,new,name=="LATCH")
            y,t=elapsed(call)
            tick=C.now()
            if k in MEDIA:
                out[k]=camera_metrics(y,d).cpu().numpy()
                out[k+"_pix"]=readings(d,y,visible,k.removeprefix("J"))
                if k=="VDR":
                    check_stream(d,y,y["measurements"])
            else:
                out[k]=evaluate(y,d)
                if name=="LATCH":
                    check_stream(d,y,seq)
            perf[k]=dict(**t,post_s=C.now()-tick)
            del y
        rows.append(out)
        logs.append(dict(batch=b,group=g,offset=offset,order=order,paths=perf,read_s=ready-tic,
                         capture_s=captured_s-ready,codec_s=codec_s-captured_s,bytes=length,digest=sha,seconds=C.now()-tic))
        print("CHECK",job,b,g,round(C.now()-tic,3),flush=True)
        del d,view,frames,jpeg,source,out
    path=S/f"stats/mainR_{job}.npz"
    with path.open("xb") as fp:
        np.savez_compressed(fp,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    n=len(batches)*64*len(labels)
    return dict(seed=seed,blocks=batches,logs=logs,hash=digest(path),work_units=n,scored_steps=n*128,
                panel=digest(R/"panel.json"),warmup=warm,setup=setup,seconds=C.now()-start)
