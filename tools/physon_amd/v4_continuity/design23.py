"""Select a single bounded pre-commit threshold rule on reserved uncut calibration families."""
import numpy as np
import torch
from common import runtime,timed,ROOT,RECEIPT,SEEDS,solid,write
from weights import trained

GRID=[(g,c,t) for t in (24,96) for g,c in ((.2,.05),(.45,.08),(.75,.10),(1.,.16),(1.4,.22))]


def contrast(rows,k):
    def aggregate(losses):
        a={name:float(np.concatenate([v[name] for v in losses]).mean()) for name in losses[0]}
        a["f1"]=2*a["tp"]/max(a["pred"]+a["truth"],1.e-10)
        a["untimed"]=2*a["same"]/max(a["pred"]+a["truth"],1.e-10)
        return a
    old=aggregate([r[0] for r in rows])
    new=aggregate([r[k+1] for r in rows])
    gain=new["f1"]-old["f1"]
    diff=new["untimed"]-old["untimed"]
    pos=new["position"]/old["position"]-1.
    loss=new["support"]/max(old["support"],1.e-8)-1.
    leak=new["dynamic"]/max(old["dynamic"],1.e-8)-1.
    over=np.concatenate([q[k+1]["support"]>1.05*q[0]["support"] for q in rows]).mean()
    objective=(gain+.10*diff-.18*max(0.,pos-.02)-.1*max(0.,loss-.04)
               -.01*max(0.,leak)-.03*max(0.,float(over)-.20))
    return dict(option=GRID[k],score=objective,gain=gain,pos=pos,loss=loss,leak=leak,over=float(over),
                old=old,new=new)


@torch.no_grad()
def main():
    with timed("load"):
        first=runtime()
        from timing23 import run
        from assess23 import metrics,start_scene
        from reconcile20 import reconcile
    rows=[]
    for j in range(4,8):
        panel=("base","short","medium","square")[j%4]
        seed=SEEDS[(j*3+j//4)%8]
        with timed("calibration",64*(len(GRID)+1),panel=panel,seed=seed):
            app=first if seed==101 else runtime(seed)
            model=trained("breaks",seed)
            m,p,old,est,key,t=start_scene(app,"cal",panel,j*32,32)
            base,aux,prior=solid(app),app.primary.model("V"),app.policy["volume"][1]
            y=reconcile(m,p,est,base,key,aux,prior)
            def extract(y):
                return {k:v.cpu().numpy() for k,v in metrics(m,y,t).items()}
            rec=[extract(y)]
            if j==4:
                check=run(m,p,est,base,aux,prior,key,model,(0.,.1,24))
                for k in ("first","x","v","pair","loss","budget","impulse"):
                    assert torch.equal(check[k],y[k]),k
                del check
            for option in GRID:
                y=run(m,p,est,base,aux,prior,key,model,option)
                rec.append(extract(y))
            rows.append(rec)
            print("GRID",j,[round(2.*q["tp"].sum()/max(1,q["truth"].sum()+q["pred"].sum()),5) for q in rec],flush=True)
    summary=[contrast(rows,k) for k in range(len(GRID))]
    chosen=max(summary,key=lambda q:q["score"])
    write(RECEIPT/"breaks.json",dict(option=chosen["option"],grid=summary,zero_gain_exact=True))
    print("SELECTED",chosen,flush=True)


if __name__=="__main__":
    main()
