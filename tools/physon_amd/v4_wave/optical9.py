"""RGB, RGB sequence, depth sequence and RGB-D. Physical state supplied only by causal prediction."""
from pathlib import Path
import torch
from gate32 import R,S,digest,read
import core32 as C
from trial7d import build
from observer7 import prior_view
from pilot7 import elapsed
from paper import load
from engine7 import World
from state8 import ConfidenceWorld
from raster9 import captured
from camera9 import MODES,SEQ,patches
from tracker9 import VisualTracker,VideoInput
from world4 import strict


@torch.no_grad()
def simulate(m,base,entry,view,frames,tracker,mode,strength=None):
    if tuple(z.frame for z in frames)!=SEQ:
        raise ValueError("Expected one reference frame and four new camera frames")
    if strength is None:
        w=World(m,base,entry[0],*view,"RISK",entry[2])
    else:
        w=ConfidenceWorld(m,base,entry[0],*view,"ENERGY",entry[2],strength)
    stream=VideoInput(w.x,frames[0],tracker,mode)
    observed=[]
    for frame in frames[1:]:
        w.advance(frame.frame)
        p=stream.packet(m,w.x,frame)
        observed.append(p)
        w.observe(p)
    w.advance(64)
    y=w.output()
    y["measurements"]=observed
    return y


def tracker(seed,mode):
    receipt=read(R/f"fit/fit9_{seed}.json")["result"]["models"][mode]
    dest=S/f"models/cam{mode}_{seed}.pt"
    assert digest(dest)==receipt["hash"]
    model=VisualTracker()
    model.load_state_dict(C.pack(dest))
    return model.eval().requires_grad_(False).cuda()


def check_pixels(d,frames,source):
    rows=[]
    for j,item in enumerate(frames):
        a=patches(d["x"][:,item.frame],item)
        mask=a["flux"]>1.2
        rows.append(dict(frame=item.frame,visible=source[:,j].float().mean((0,1)).tolist(),
                         mismatch=int((mask!=source[:,j]).sum())))
    return rows


def pilot(seed):
    from learn9 import profile
    strict()
    m,base,paths=build(seed)
    d=load("dev")
    view=prior_view(d)
    p=VisualTracker().requires_grad_(False).eval().cuda()
    warm,_=captured(d["x"][:8],2026129290)
    del warm
    tick=C.now()
    frames,source=captured(d["x"],2026129210)
    rendered=C.now()-tick
    checks=check_pixels(d,frames,source)
    for mode in ("A","VD"):
        y,perf=elapsed(lambda:simulate(m,base,paths["HR"],view,frames,p,mode))
        if mode=="A":
            simple=perf
        else:
            deep=perf
        del y
    bench=profile()
    return dict(status="PASS",n=64,sensor_s=rendered,analytic=simple,deep=deep,visibility=checks,train=bench,
                work_units=128+bench["work_units"])
