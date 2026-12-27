"""Independent non-confirmation replay at new public shapes. Only the check stream is used here."""
from apparatus import specimen_group
from trial import now
from world import runtime,start,frozen,energy
from branches import share,temporal_check
import torch


@torch.no_grad()
def exercise(seed):
    api=runtime(seed);net=api.parent.parent.network(10)
    results=[];tick=now()
    for split,amp in (("jointdev",.035),("jointdev",.92)):
        opened,active,private=specimen_group(api,split,64 if amp<.1 else 128,32,amp=amp)
        m,rig,cut,p,packets=opened
        z,h=frozen(api,m,rig,p,packets)
        w=start(m,p,z,net,None,active[3])
        y=share(w,p,group=3)
        study=temporal_check(w,p)
        short,lat=cut.transplant(m,p,z)
        x=start(cut,short,lat,net,None,active[3])
        b=share(x,short,group=3)
        result=dict(level=amp,shape=m.shape,max_error=max(y["res"],b["res"]),resume=study,
                    same_material=z is lat)
        assert z is lat
        print(result,flush=True)
        results.append(result)
    return dict(tests=results,verified=True,physics=max(r["max_error"] for r in results),wall_s=now()-tick,work_units=4*18*64)
