"""Measure the real pinned inversion and integration workload, excluding the first warm-up."""
from common import runtime, timed, solid, estimate, SEEDS, RECEIPT, write, LOG
from time import monotonic
import torch
import numpy as np


@torch.no_grad()
def run():
    t0=monotonic()
    with timed("load"):
        app=runtime()
        import scenes
        from actions19 import action
        from reconcile20 import reconcile
        net=solid(app)
    peaks=[]
    for j,n in enumerate((8,8,16,32,32,32)):
        start=sum((8,8,16,32,32,32)[:j])
        t=monotonic()
        with timed("prepare",2*n,start=start,warmup=not j):
            m,rig,_,p,d,frames=scenes.prepare(app,"bench","world","base",start,n)
        with timed("estimate",2*n,start=start,warmup=not j):
            old,est=estimate(app,m,rig,p,frames)
        with timed("truth",2*n,start=start,warmup=not j):
            y=action(m,p,scenes.oracle(d),None,"strike")
        with timed("predict",2*n,start=start,warmup=not j):
            z=action(m,p,est,net,"strike")
        with timed("joint20",2*n,start=start,warmup=not j):
            a=reconcile(m,p,est,net,"strike",app.primary.model("V"),app.policy["volume"][1])
        secs=monotonic()-t
        assert max(float(arm["residual"].max()) for arm in (z,y,a))<=2.e-5
        assert not any(bool(arm["violations"].any()) for arm in (z,y,a))
        true=y["first"][:,m.b<m.bound]
        peak=max(q["peak_mib"] for q in LOG[-5:])
        row=dict(start=start,families=n,batch=2*n,seconds=secs,rate=2*n/secs,peak=peak,
                 warmup=not j,breaks=[float(((true>0)&(true<=u)).float().sum(1).mean()) for u in (64,80,96,112,160)],
                 position=[float((a1["x"][:,-1,:m.bound]-y["x"][:,-1,:m.bound]).norm(dim=-1).mean()) for a1 in (z,a)])
        peaks.append(row)
        print("BASELINE",row,flush=True)
        del z,y,a,frames,d
    write(RECEIPT/"baseline.json",dict(batches=peaks,total_s=monotonic()-t0,
          torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name()))


if __name__=="__main__":
    run()
