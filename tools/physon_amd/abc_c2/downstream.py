import torch
from trial import profile,checkout,now
import teacher
from solver import probe
from plate import Plate


@torch.no_grad()
def baseline(seed):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    m=Plate()
    v,p=teacher.observe(m,"dev",0,64)
    a,b,c=[probe(m,v,p,j,reference=True) for j in (128,256,512)]
    def diff(x,y):
        u,w=x["count"].shape[0],x["force"].shape[1]
        nxt=y["force"].shape[1]
        tx=x["hit"].clamp_max(w)/w
        ty=y["hit"].clamp_max(nxt)/nxt
        select=lambda r: (r["hit"].reshape(-1,6)[:,4]-r["hit"].reshape(-1,6)[:,5]).sign()
        return dict(mean=float((tx-ty).abs().mean()),count=u,flips=int(((x["hit"]<=w)!=(y["hit"]<=nxt)).sum()),
                    local_change=int((select(x)!=select(y)).sum()),local_comparable=int((select(x)!=0).sum()))
    stats=dict(coarse=diff(a,b),fine=diff(b,c),max_res=float(c["residual"].max()))
    print(stats,flush=True)
    trials=[]
    for n in (16,32,64,128):
        io=[teacher.observe(m,"bench",128*i,n) for i in range(4)]
        row=profile(lambda i:probe(m,*io[i],reference=True),n*6,n*6,1,3)
        trials.append(row)
        print(n,row,flush=True)
    return dict(reference=stats,trials=trials,work_units=3*384+4*6*(16+32+64+128),base=checkout())


def execute(arm,seed,graph):
    if arm=="profile":return baseline(seed)
    if arm in ("fit","speed"):
        from learn import fit,speed
        return (speed if arm=="speed" else fit)(seed)
    if arm in ("grid","cal","confirm"):
        from scoring import sweep,run
        if arm=="grid":return sweep(seed)
        return run(seed,cal=arm=="cal")
    raise ValueError(arm)
