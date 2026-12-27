"""Private 3-D reference and measurement generation, always independent of the predictor."""
import torch
from trial import PREFIX,SPLIT,locked
from materials import specimens,field,regime,survey
from evidence import TIMES
from world import domain,start


def frames(rig,w,split,offset,times=TIMES):
    from rig13 import ImageSet,raster
    result={}
    for step in times:
        seed=PREFIX+SPLIT[split]+90884500+offset*201+step
        image=raster(rig,w.frames[step][0].contiguous(),step,seed,split in ("noise","both","jointdev"),2)
        if split=="blank":image=ImageSet(step,torch.zeros_like(image.rgb),torch.zeros_like(image.z))
        result[step]=image
    return result


def specimen_group(api,split,offset,n=32,amp=None):
    if split in ("test","width","both","low","noise","blank","notch","mesh","fine","deform","twins","paired"):locked()
    m,rig,cut=domain(api,split)
    p,d=specimens(m,split,offset,n)
    snapshots=survey(m,rig,p,d,split,offset)
    if amp is not None:d["height"]=torch.full_like(d["height"],float(amp))
    if split in ("low","twins"):d["height"]=torch.full_like(d["height"],.035)
    if split=="notch":
        # The subsequent action sees the milled shell, not new observations of the interior.
        from grid19 import ArrayRig
        new,truth=cut.transplant(m,p,field(d))
        shape=cut;visible=ArrayRig(cut)
    else:new,truth,shape,visible=p,field(d),m,rig
    w=start(shape,new,truth,None,regime(d),d["height"])
    images=frames(visible,w,split,offset)
    return (m,rig,cut,p,snapshots),(shape,visible,new,d["height"],images),(d,w)
