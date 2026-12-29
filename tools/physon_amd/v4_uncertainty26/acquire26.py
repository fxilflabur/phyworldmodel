"""Generate paired synthetic images. Only the public tuple leaves the measurement boundary."""
import torch
from setup26 import STAGES,SHAPES,SPACE
from common import SHAPES as GRIDS
from scenes import population,PANELS,image_seed
from grid19 import probe,ArrayRig
from probe16 import expose,PULSE
from rig13 import ImageSet,raster,WIDTH
from memory22 import sequential
from writeback import TIMES


@torch.no_grad()
def measure(app,stage,panel,start,n):
    if stage in ("pilot","train","dev","tune","train2","dev2"):
        assert panel in SHAPES[:4]
    if stage in ("test","repeat","challenge"):
        from seal26 import authorized
        assert authorized(stage,panel,start,n)
    source={"notch":"long","swap":"base","blank":"base","held":"long"}.get(panel,panel)
    identity=[SPACE,STAGES.index(stage),SHAPES.index(panel),PANELS.index(source)]
    code={"notch":4,"joint":6,"held":4}.get(panel,SHAPES.index(panel) if panel in SHAPES[:4] else 0)
    m,rig,groove=app.primary.domain(GRIDS[code])
    public,hidden=population(m,identity,start,n)
    acq,res=probe(m,public,truth=hidden)
    assert not (res>2.e-5).any()
    noisy=panel=="joint"
    probes=[expose(rig,acq[:,i].contiguous(),t,image_seed(identity,start,200+i),noisy)
            for i,t in enumerate(PULSE)]
    interior=dict(material=hidden["field"],absent=hidden["gap"])
    if panel in ("notch","joint","held"):
        p,interior=groove.transplant(m,public,interior)
        g,camera=groove,ArrayRig(groove)
    else:
        p,g,camera=public,m,rig
    ref=sequential(g,p,interior,None)
    frames=[]
    for j,t in enumerate(TIMES):
        gen=torch.Generator(device=g.device).manual_seed(image_seed(identity,start,500+j))
        noise=torch.randn((n,g.n,3),device=g.device,generator=gen).repeat_interleave(2,0)
        image=raster(camera,ref.frames[t][0]+noise*(.0019 if noisy else .0006),t)
        bars=torch.rand((n,3,1,1),device=g.device,generator=gen).repeat_interleave(2,0)*WIDTH
        hide=(camera.range[None,None,None,:]-bars).abs()<(16 if noisy else 3)
        if panel=="blank":
            hide=torch.ones_like(hide)
        frames.append(ImageSet(t,image.rgb.masked_fill(hide[...,None],0),image.z.masked_fill(hide,0)))
    seen=m,rig,public,probes,g,camera,p,frames
    return seen,ref,hidden


def swap_images(shown):
    from images_r import reversed_twins
    return (*shown[:-1],reversed_twins(shown[-1]))
