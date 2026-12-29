"""Independent optical inputs for recovery. Ground truth is never available to writeback.py."""
import torch,time,numpy as np
from frozen import WORK,ROOT,RECEIPT,SEEDS,write,sha,estimate,solid,timed,SHAPES
from scenes import population,PANELS,image_seed
from grid19 import probe,ArrayRig
from probe16 import expose,PULSE
from rig13 import ImageSet,raster,WIDTH
from matter16 import specimen
from memory22 import sequential,suffix,drive
from writeback import TIMES,inputs,pad

STAGES=("pilot","fit","dev","tune","example","independent","extra")
SETS=("base","short","medium","square","long","joint","blank","notch","noisy")
CODES=dict(base=0,short=1,medium=2,square=3,long=4,joint=6,blank=0,notch=4,noisy=0)


def acquisition(app,stage,panel,start,n):
    if stage in ("fit","dev","tune","pilot"):
        assert panel not in ("long","joint","notch")
    src="noise" if panel=="noisy" else "long" if panel=="notch" else panel
    identity=[2026122924,STAGES.index(stage),SETS.index(panel),PANELS.index(src)]
    m,rig,cut=app.primary.domain(SHAPES[CODES[panel]])
    public,truth=population(m,identity,start,n)
    z=dict(material=truth["field"],absent=truth["gap"])
    noisy=panel in ("noisy","joint")
    acquisition,_=probe(m,public,truth=truth)
    survey=[expose(rig,acquisition[:,i].contiguous(),t,image_seed(identity,start,200+i),noisy) for i,t in enumerate(PULSE)]
    if panel=="notch":
        p,z=cut.transplant(m,public,z)
        g=cut
        camera=ArrayRig(g)
    else:
        p,g,camera=public,m,rig
    ref=sequential(g,p,z,None)
    frames=[]
    for j,t in enumerate(TIMES):
        generator=torch.Generator(device=g.device).manual_seed(image_seed(identity,start,500+j))
        noise=torch.randn((n,g.n,3),device=g.device,generator=generator).repeat_interleave(2,0)
        image=raster(camera,ref.frames[t][0]+noise*(.0019 if noisy else .0006),t)
        bars=torch.rand((n,3,1,1),device=g.device,generator=generator).repeat_interleave(2,0)*WIDTH
        hide=(camera.range[None,None,None]-bars).abs()<(16 if noisy else 3)
        if panel=="blank":
            hide=torch.ones_like(hide)
        frames.append(ImageSet(t,image.rgb.masked_fill(hide[...,None],0),image.z.masked_fill(hide,0)))
    return (m,rig,public,survey,g,camera,p,frames),ref


def prior(app,visible):
    m,rig,public,survey,g,camera,p,frames=visible
    _,z=estimate(app,m,rig,public,survey)
    w=sequential(g,p,z,solid(app))
    return z,w,inputs(g,camera,p,z,w,frames)


def reversed_twins(frames):
    swap=torch.arange(len(frames[0].rgb),device=frames[0].rgb.device)^1
    return [ImageSet(f.step,f.rgb[swap],f.z[swap]) for f in frames]


def collect(apps,stage):
    out=WORK/stage
    out.mkdir(exist_ok=False,parents=True)
    count={"pilot":5,"fit":48,"dev":8}[stage]
    rows=[]
    for j in range(count):
        n=((8,16,32,32,32)[j] if stage=="pilot" else 32)
        panel=("base","short","medium","square")[j%4] if stage!="pilot" else "base"
        if stage=="fit" and j%9==8:
            panel="noisy"
        seed=SEEDS[(j+j//4)%8] if stage!="pilot" else 101
        app=apps[seed]
        t=time.monotonic()
        with timed("sensing",2*n,stage=stage,j=j):
            shown,ref=acquisition(app,stage,panel,j*32,n)
            m=shown[4]
            p=shown[6]
        with timed("predict",2*n,stage=stage,j=j):
            _,w,z=prior(app,shown)
            target=torch.cat((specimen(ref.x-w.x,m.axes(p)),specimen(ref.v-w.v,m.axes(p))),-1)
            cache=pad(dict(z,features=z["features"].half(),target=target.half()))
            assert all(v.isfinite().all() for v in cache.values())
        with timed("cache",2*n,stage=stage,j=j):
            f=out/f"series_{j:03d}.pt"
            with f.open("xb") as fp:
                torch.save({k:v.cpu() for k,v in cache.items()},fp)
            rows.append(dict(panel=panel,seed=seed,n=n,name=f.name,start=j*32,sha=sha(f),seconds=time.monotonic()-t,
                        position=float(target[...,:3].norm(dim=-1).mean()),velocity=float(target[...,3:].norm(dim=-1).mean())))
        print("CACHE",stage,j,rows[-1],flush=True)
        del shown,ref,z,cache,w
    write(out/"manifest.json",dict(split="fit" if stage=="fit" else "cal" if stage=="dev" else stage,items=rows))
