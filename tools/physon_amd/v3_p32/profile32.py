"""Fixed-size repeatability and true, distinct-window throughput on dev only."""
import time
import torch
import core32 as C
from fit32 import restore
from run32 import configure,cohort,validate
from engine32 import Mode,forecast,user_inputs


@torch.no_grad()
def sweep(seed):
    m=C.Mesh()
    nets=restore("T",seed)
    data=cohort("dev")
    def run(n,b):
        xs,events=[],[]
        wall=[]
        peak=0.
        start=C.now()
        for i in range(0,n,b):
            d={k:v[i:i+b] for k,v in data.items()}
            a,c=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.reset_peak_memory_stats()
            a.record()
            z=forecast(m,nets,*user_inputs(d,C.EARLY),C.EARLY,Mode(True))
            c.record()
            c.synchronize()
            validate(z)
            peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
            wall.append(a.elapsed_time(c))
            xs.append(z["x"][:,-1].clone())
            events.append(z["first"])
            del z
        elapsed=C.now()-start
        return torch.cat(xs),torch.cat(events),dict(batch=b,scenes=n,seconds=elapsed,rate=n/elapsed,
                                                      peak_mib=peak,cuda_ms=wall)
    def diff(a,b):
        d=(a[0]-b[0]).abs()
        return dict(max=float(d.max()),mean=float(d.mean()),times=int((a[1]!=b[1]).sum()),
                    end_mask=int(((a[1]<=256)!=(b[1]<=256)).sum()))
    comparisons=[]
    for strict,mixed in ((False,True),(True,True),(True,False)):
        configure(strict,mixed)
        forecast(m,nets,*user_inputs({k:v[:4] for k,v in data.items()},C.EARLY),C.EARLY,Mode(True),stop=84)
        a,b=run(16,16),run(16,16)
        compare=dict(deterministic=strict,mixed=mixed,repeat=diff(a,b),profile=a[2])
        print("REPEAT",compare,flush=True)
        comparisons.append(compare)
    assert comparisons[-1]["repeat"]["times"]==0 and comparisons[-1]["repeat"]["max"]==0.
    checks=[]
    for bs in (4,8):
        alt=run(16,bs)
        checks.append(dict(**alt[2],delta_vs_16=diff(b,alt)))
        print("BATCH",checks[-1],flush=True)
    rows=[]
    ref=None
    for bs in (16,32,64):
        result=run(64,bs)
        if ref is None:
            ref=result
        rows.append(dict(**result[2],delta_vs_16=diff(ref,result)))
        print("SWEEP",rows[-1],flush=True)
    cfg=max(rows,key=lambda v:v["rate"])
    return dict(comparisons=comparisons,small=checks,rows=rows,fastest=cfg["batch"],arm="T",seed=seed)
