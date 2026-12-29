"""Single-device benchmark, independent families, actual inversion, replay and suffix."""
import time
import torch
import numpy as np
from common import runtime, timed, sync, LOG, RECEIPT, write, solid, estimate


@torch.no_grad()
def main():
    with timed("setup"):
        app = runtime()
        import population25 as scenes
        import transfer25 as transport
        from memory22 import drive, suffix
        net = solid(app)
    trials = []
    start = 0
    for index,n in enumerate((8,16,32,64,64,64)):
        sync()
        t = time.monotonic()
        marker = len(LOG)
        with timed("observe", 2*n):
            m, g, p, d, rig, images = scenes.observe(app, "bench","long",start,n)
        with timed("inversion", 2*n):
            _, est = estimate(app,m,rig,p,images)
        with timed("fine_ref", 2*n):
            truth = scenes.from_start(g,p,scenes.oracle(d),None)
        with timed("predicted_prefix", 2*n):
            state, short = transport.prefix(m,p,est,net)
            controls = {k:g.interpolate(v) for k,v in drive(m,p).items()}
        with timed("proposals", 2*n):
            b, lb = transport.lift(g,state)
            c, lc = transport.lift(g,state,transport.replay(g,short))
        with timed("suffix",2*n):
            ref = suffix(g,truth,controls)
            qb = suffix(g,b,controls)
            qc = suffix(g,c,controls)
        with timed("score",2*n):
            pos = lambda q: float((q["x"][:,:,:m.bound]-ref["x"][:,:,:m.bound]).norm(dim=-1).mean())
            checks = {k:float(torch.maximum(lb[k],lc[k]).amax()) for k in lb}
            values = dict(projection=pos(qb), replay=pos(qc), ledger=checks)
        duration = time.monotonic()-t
        record = dict(start=start,families=n,batch=2*n,warmup=index==0,seconds=duration,
                      rate=2*n/duration,peak_mib=max(row["peak_mib"] for row in LOG[marker:]),**values)
        trials.append(record)
        print("BATCH",record,flush=True)
        start += n
        del p,d,images,truth,qb,qc,ref,short,state,b,c
    write(RECEIPT/"baseline.json",dict(batches=trials,torch=str(torch.__version__),numpy=np.__version__,
                                       gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
