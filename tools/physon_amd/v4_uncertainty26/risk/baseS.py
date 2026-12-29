"""Independent FT26S namespace with the frozen candidate library."""
import torch
import sys
import os
from pathlib import Path
from setup26 import ROOT,PARENT,HERE,SEEDS,RUN,watch,claim,sha,jsonread,jsonwrite,checkpoint

HOME=ROOT/"risk"
SPACE=2026122965
STAGES=("pilot","train","dev","tune","test","debug")
PANELS=("base","short","medium","square","notch","joint")
SEAL="cee57da80188b66f7daa0aed617ea1866f70e284cce50f511379108231ffb80c"


def load_parent():
    assert sha(ROOT/"seal.json")==SEAL
    spec=jsonread(ROOT/"seal.json")
    for name,digest in spec["files"].items():
        assert sha(HERE/name)==digest,name
    return spec


def boot(seeds=SEEDS,device="cuda"):
    spec=load_parent()
    if device=="cuda":
        assert os.environ.get("FT_RECEIPT") and os.environ.get("CUDA_VISIBLE_DEVICES") in ("5","6","7")
        assert torch.cuda.device_count()==1
    sys.path.insert(0,str(PARENT))
    import portable23
    assert Path(portable23.__file__).resolve()==PARENT/"portable23.py"
    portable23.boot()
    from common import runtime
    apps={s:runtime(s,device) for s in seeds}
    from bank26 import modules
    return apps,{s:modules(apps[s],True,spec["weights"]) for s in seeds}


def jobs():
    for stage,count in (("train",32),("dev",8),("tune",8)):
        for code in (3,2,0,1):
            for j in range(code,count,4):
                condition=("normal","normal","noisy","internal")[(j+j//4)%4]
                yield f"{stage}_{j:02d}",(stage,PANELS[code],condition,j,64)


def acquire(app,stage,panel,condition,j,n):
    from common import SHAPES
    from scenes import population,PANELS as P0,image_seed
    from grid19 import ArrayRig,probe
    from probe16 import PULSE,expose
    from memory22 import sequential
    from rig13 import ImageSet,raster,WIDTH
    from writeback import TIMES
    if stage=="test":
        from sealS import permit
        assert permit(stage,panel,condition,j,n)
    else:
        assert panel in PANELS[:4]
    noisy=condition in ("noisy","joint")
    stress=condition in ("internal","joint")
    code=PANELS.index(panel)
    sensor=("normal","noisy","internal","joint").index(condition)
    shape=SHAPES[6 if panel=="joint" else code]
    identity=[SPACE,STAGES.index(stage),code,sensor,P0.index("joint" if stress else "base")]
    m,rig,cut=app.primary.domain(shape)
    start=j*128
    public,h=population(m,identity,start,n)
    acq,res=probe(m,public,truth=h)
    assert res.max()<=2.e-5
    survey=[expose(rig,acq[:,i].contiguous(),t,image_seed(identity,start,200+i),noisy) for i,t in enumerate(PULSE)]
    z=dict(material=h["field"],absent=h["gap"])
    if code>=4:
        p,z=cut.transplant(m,public,z)
        g,cam=cut,ArrayRig(cut)
    else:
        p,g,cam=public,m,rig
    world=sequential(g,p,z,None)
    images=[]
    for i,t in enumerate(TIMES):
        gen=torch.Generator(device=g.device).manual_seed(image_seed(identity,start,500+i))
        eps=torch.randn((n,g.n,3),device=g.device,generator=gen).repeat_interleave(2,0)
        im=raster(cam,world.frames[t][0]+eps*(.0019 if noisy else .0006),t)
        bars=torch.rand((n,3,1,1),device=g.device,generator=gen).repeat_interleave(2,0)*WIDTH
        mask=(cam.range[None,None,None,:]-bars).abs()<(16 if noisy else 3)
        images.append(ImageSet(t,im.rgb.masked_fill(mask[...,None],0),im.z.masked_fill(mask,0)))
    return (m,rig,public,survey,g,cam,p,images),world,h
