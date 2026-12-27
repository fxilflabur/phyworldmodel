"""Training-only records for four independent Transformer tasks on one shared queue."""
import hashlib
import torch
import numpy as np
import core32 as C
from gate32 import S,W,R,digest,read,persist
from base14 import strict,solid,prior2,build as prior_builder,packets,prior_view,timed
from scenes13 import Mesh3,generate3
from volume13 import DATES,hypotheses,expand
from rig13 import Rig,take_images
from observer13 import predict,body_mean
from belief14 import bank,evidence
from memory11 import propagate,CLOCK
from restore12 import robust
from camera9 import CameraFrame,patches
from raster9 import captured
from inputs7 import materials
from paper import STARTS,split

BLOCKS={11:8,12:8,13:8,14:16}


def cpu(payload):
    return {k:v.detach().cpu().contiguous() for k,v in payload.items()}


def jpeg(frames,q):
    """Explicit byte encoding and decoding. Returns the exact same depth arrays."""
    import cv2
    cv2.setNumThreads(1)
    if q==0:
        return frames,0,"lossless"
    out=[]
    code=hashlib.sha256()
    size=0
    for f in frames:
        pixels=[]
        for a in f.rgb.cpu().numpy():
            ok,z=cv2.imencode(".jpg",a[...,::-1].copy(),[cv2.IMWRITE_JPEG_QUALITY,q])
            assert ok
            code.update(z.tobytes())
            size+=z.nbytes
            x=cv2.imdecode(z,cv2.IMREAD_COLOR)
            assert x.shape==(512,512,3)
            pixels.append(x[...,::-1].copy())
        out.append(CameraFrame(f.frame,torch.from_numpy(np.stack(pixels)).to(f.rgb.device),f.depth))
    return out,size,code.hexdigest()


@torch.no_grad()
def bond(group,i,seed):
    m,base,methods=prior_builder(seed)
    start=i*64
    d=prior2(group,start)
    view=prior_view(d)
    s,params=split(group)
    data={k:v[start:start+64] for k,v in params.items()}
    label=materials(STARTS[s]+np.arange(start,start+64),data).cuda()
    rng=torch.Generator(device="cuda").manual_seed(9100100+i+100*s)
    b=torch.arange(64,device="cuda")[:,None]
    all_x=[]
    all_y=[]
    all_active=[]
    for xb in (False,True):
        # Sampling is uniform and independent of fracture labels.
        idx=torch.rand((64,m.e),device="cuda",generator=rng).topk(1024,dim=1).indices
        z=propagate(m,base,methods["HR"],view,packets(m,d,xb),store=idx)
        assert len(z["samples"])==len(CLOCK)
        for (x,live),frame in zip(z["samples"],CLOCK):
            # Force is integrated over the following two frames. Label the midpoint of that interval.
            dead=(d["first"][b,idx]<=4*frame+4)
            y=torch.cat((dead[...,None],label[b,idx]),-1)
            all_x.append(x);all_y.append(y);all_active.append(live)
    return dict(x=torch.cat(all_x),label=torch.cat(all_y),live=torch.cat(all_active)),dict(batch=64,steps=128,paths=2)


@torch.no_grad()
def image(group,i,seed):
    start=i*64
    d=prior2(group,start)
    degraded=group=="fit" and i in (2,5)
    quality=([65,52,78,65,65,84,0,60][i] if group=="fit" else 65)
    uid=(0 if group=="fit" else 100)+i
    sensor,truth=captured(d["x"],203301000+uid,degraded)
    t=C.now()
    frames,n,h=jpeg(sensor,quality)
    secs=C.now()-t
    gen=torch.Generator(device="cuda").manual_seed(203302000+uid)
    inputs=[]
    target=[]
    for j,frame in enumerate(frames):
        ref=d["x"][:,frame.frame]
        diff=torch.randn(ref.shape,device=ref.device,generator=gen)*(.022+.011*j)
        x=ref if j==0 else ref+diff.clamp(-.125,.125)
        inputs.append(robust(patches(x,frame)))
        target.append(ref-x)
    pool={k:torch.stack([a[k] for a in inputs],1).half() for k in inputs[0]}
    pool.update(target=torch.stack(target,1),visible=truth)
    return pool,dict(batch=64,frames=320,quality=quality,stress=degraded,codec_s=secs,bytes=n,jpeg=h)


@torch.no_grad()
def motion(group,i,seed):
    m=Mesh3("cuda")
    rig=Rig(m)
    d=generate3(m,13,group,i*64,64)
    y=d["truth"]
    net=solid(seed)
    images=take_images(rig,y,13,group,i)
    truth=torch.stack([body_mean(m,torch.cat((y["x"][:,k//4],y["v"][:,k//4]),-1)) for k in DATES],1)
    x=[]
    target=[]
    modes=[("multi",.84,.43),("multi",.92,.72),(("single","second","third")[i%3],.82,.52),
           ("multi",.65,.29)]
    for mode,a,b in modes:
        sensor=[q.select(mode) for q in images]
        p=predict(rig,net,None,d["public"],sensor,"fixed",alpha=a,beta=b)
        x.append(p["tokens"])
        target.append(truth-p["pre"])
    return dict(x=torch.cat(x),label=torch.cat(target)),dict(batch=64,passes=4,views=3,dates=DATES,
           hit_min=float(y["hit"].min()),hit_max=float(y["hit"].max()))


@torch.no_grad()
def hidden(group,i,seed):
    m=Mesh3("cuda")
    rig=Rig(m)
    d=generate3(m,14,group,16*i,16)
    y=d["truth"]
    net=solid(seed)
    images=take_images(rig,y,14,group,i)
    w,e=bank(rig,net,d["public"],images,None,1.)
    # Another trajectory bank with uncertain launch trains robustness without access to fitted FT13.
    unobserved=d["public"]
    q=expand(dict(unobserved,v=unobserved["v"]+d["bias"]),4)
    z=predict(rig,net,None,hypotheses(m,q),images,"fixed",repeat=4)
    e2=evidence(rig,z,images,False)
    names=torch.arange(4,device=m.device).repeat(16)
    acc=lambda u:float((u["explicit"][:,-1].argmax(-1)==names).float().mean())
    return dict(x=torch.cat((e["tokens"],e2["tokens"])),label=names.repeat(2)),dict(families=16,batch=64,
                  four_way=acc(e),uncertain=acc(e2),draws=320,blind_at_start=bool((e["tokens"][:,0]==0).all()))


@torch.no_grad()
def build_cache(stage,j):
    group,i=("dev",0) if j==0 else ("fit",j-1)
    assert 0<=j<=BLOCKS[stage] and not (R/"lock.json").exists()
    seed=101 if not j else 101+(i%8)
    fn={11:bond,12:image,13:motion,14:hidden}[stage]
    start=C.now()
    (z,extra),timer=timed(lambda:fn(group,i,seed),64)
    n=len(next(iter(z.values())))
    for v in z.values():
        assert len(v)==n and torch.isfinite(v).all()
    blob=cpu(z)
    sync=C.now()
    dst=S/f"work/cache{stage}_{j}.pt"
    C.store(dst,blob)
    h=digest(dst)
    end=C.now()
    print("CACHE",stage,j,n,round(end-start,3),flush=True)
    return dict(stage=stage,group=group,shard=i,teacher=seed,work_units=64,name=dst.name,sha=h,rows=n,
                size=dst.stat().st_size,stats=extra,timing=timer,write_s=end-sync,wall_s=end-start)


# Keep the dispatch function separate from the frozen FT7 constructor of the same name.
def build(stage,j):
    strict()
    return build_cache(stage,j)


def receipt(stage,j):
    phase=("devcache" if stage==11 else "devcache-r1") if j==0 else "cache"
    return read(R/phase/f"cache{stage}_{j}.json")["result"]


def dataset(stage,dev):
    zs=[]
    for j in ([0] if dev else range(1,BLOCKS[stage]+1)):
        v=receipt(stage,j)
        f=S/"work"/v["name"]
        assert v["group"]==("dev" if dev else "fit") and digest(f)==v["sha"]
        zs.append(C.pack(f))
    return {k:torch.cat([q[k] for q in zs]).cuda() for k in zs[0]}
