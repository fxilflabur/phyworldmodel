"""Bootstrap the verified FT10 runtime before loading the material visualization module.

GPU uses the registered renderer as-is. CPU provides an independent eager cross-check on six paths.
"""
import os,sys
from pathlib import Path
import numpy as np
import torch
FINGERPRINT="6a34fbaaa5ff77f4d40abf2a9c9acb664095f9b1d06637e7a892f39e1db327ef"
sys.path.insert(0,str(Path(os.environ["FT_ROOT"])/"bundles"/FINGERPRINT[:16]))
import bridge
from common import runtime,sha,read,solid,RECEIPT,write,save
assert sha(bridge.DIR/"manifest.json")==FINGERPRINT
assert sha(bridge.DIR/"bridge.py")==read(bridge.DIR/"manifest.json")["bridge.py"]


@torch.no_grad()
def cpu():
    app=runtime(101,"cpu")
    from simulate_c import construct
    from glass22 import source,METRICS
    raw=source()
    masks=np.array([False,True])
    labels=[]
    x=[]
    times=[]
    for name in ("original","broad","reference"):
        net=solid(app) if name=="reference" else bridge.network(app,name,read(bridge.WORK/"lock.json")["weights"])
        w,_,_=construct(app,raw,np.repeat(raw["materials"],2,axis=0),np.full(2,5.5),masks,
                        net,np.full(2,31 if name=="reference" else 0,dtype=np.int64))
        before=w.live.clone()
        history=[w.x.clone()]
        for j in range(600):
            costs=w.tick()
            assert not costs[:,[METRICS.index("dead_force"),METRICS.index("invalid")]].any()
            history.append(w.x.clone())
        new=before&~w.live
        # The reported count is for the board. Store times on both bodies for the independent check.
        tally=(new&(w.m.b<245)).sum(1).tolist()
        labels.extend(tally)
        x.append(torch.stack(history,0))
        times.append(torch.where(new,(w.first-160.).round(),0.).int())
        print("EAGER",name,tally,flush=True)
    save(RECEIPT/"eager.npz",dict(x=torch.cat(x,1),first=torch.cat(times,0)))
    write(RECEIPT/"eager.json",dict(counts=labels,sha=sha(RECEIPT/"eager.npz")))


if __name__=="__main__":
    if sys.argv[1]=="cpu":
        cpu()
    elif sys.argv[1]=="gpu":
        runtime(101)
        bridge.render_data()
    else:
        raise SystemExit("Choose cpu or gpu")
