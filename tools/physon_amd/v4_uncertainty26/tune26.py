"""Choose a single inverse temperature on uncut calibration sets."""
import torch
import sys
import numpy as np
from setup26 import ROOT,SEEDS,SHAPES,boot,claim,watch,sha,jsonwrite,jsonread

CAL=ROOT/"calibration"


def second_stage():
    values=[jsonread(ROOT/"models26b"/f"fit_{seed}.json")["dev"] for seed in SEEDS]
    d=np.array(values).mean(0)
    return bool(d[3]<d[2] and d[5]<d[4])


@torch.no_grad()
def gather():
    with watch("load"):
        apps=boot(seeds=SEEDS)
        from acquire26 import measure
        from common import save
        from bank26 import modules,forecast
        from scores26 import proceed,score
        second=second_stage()
        assert second
    for j in claim("calibrate",[(i,i) for i in (3,7,2,6,0,4,1,5)]):
        seed=SEEDS[j]
        panel=SHAPES[j%4]
        app=apps[seed]
        with watch("calibration",128,seed=seed,batch=128,shape=panel):
            nets=modules(app,second)
            shown,world,hidden=measure(app,"tune",panel,j*64,64)
            m,p=shown[4],shown[6]
            model=forecast(app,shown,nets,0.)
            out,info=proceed(app,m,p,model)
            d=score(m,out,world.finish(),hidden,model)
            f=CAL/f"sample_{seed}.npz"
            save(f,d)
            assert (d["mass"]>=1.).all()
            jsonwrite(f.with_suffix(".json"),dict(seed=seed,shape=panel,sha=sha(f),**info))
            print("CAL",seed,d["position"].mean(0),d["dynamic"].mean(0),flush=True)
            del out,d,model,world,shown


def choose():
    boot(device="cpu")
    from bank26 import GRID,PRIOR
    source={}
    batches=[]
    for seed in SEEDS:
        f=CAL/f"sample_{seed}.npz"
        row=jsonread(f.with_suffix(".json"))
        assert row["sha"]==sha(f)
        source[f.name]=row
        with np.load(f,allow_pickle=False) as z:
            batches.append({k:z[k] for k in z.files})
    d={k:np.concatenate([batch[k] for batch in batches]).astype(np.float64) for k in batches[0]}
    assert len(d["costs"])==1024
    grid=[]
    for t in GRID:
        z=np.log(np.asarray(PRIOR))[None]-t*d["costs"]
        weight=np.exp(z-z.max(1,keepdims=True))
        weight/=weight.sum(1,keepdims=True)
        brier=np.einsum("bi,bij,bj->",weight,d["gram"],weight)/d["valid"].sum()
        k=weight.argmax(1)
        selection=np.arange(len(k)),k
        row=dict(inverse=t,brier=float(brier),counts=np.bincount(k,minlength=4).tolist())
        for metric in ("position","dynamic","leakage","support"):
            row[metric]=float(d[metric][selection].mean())
        row["f1"]=float(2*d["tp"][selection].sum()/(d["truth"][selection]+d["pred"][selection]).sum())
        print("GRID",row,flush=True)
        grid.append(row)
    best=min(grid,key=lambda r:(r["brier"],r["inverse"]))
    jsonwrite(CAL/"rule.json",dict(prior=PRIOR,inverse=best["inverse"],grid=grid,source=source,
                                  second=second_stage(),cases=len(k)))


if __name__=="__main__":
    {"gather":gather,"choose":choose}[sys.argv[1]]()
