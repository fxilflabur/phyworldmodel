"""Pre-confirmation selective control, independent of the original frozen strategy."""
import torch
from statistics import mean
from gate32 import read,digest,persist,W,R,success
from base14 import strict,build,prior2,prior_view,packets,advance,POLICY
from metrics14 import cost,score11
from fit14 import learned
from audit14 import CAL_SEEDS,select11
from select11 import GRID,run


@torch.no_grad()
def check(index):
    assert not (R/"lock.json").exists()
    strict()
    d=prior2("cal")
    view=prior_view(d)
    logs=[]
    for seed in CAL_SEEDS:
        m,base,entry=build(seed)
        net=learned(11,seed)
        stats={}
        for mode in ("X","XB"):
            seq=packets(m,d,mode=="XB")
            y=run(m,base,entry["HR"],view,seq,net,GRID[index])
            assert not any(t>48 for t,*_ in y["logs"]) and not (y["cause"]==3).any()
            stats[mode]=cost(*score11(y,d))
        logs.append(stats)
    avg={k:{name:mean(q[k][name] for q in logs) for name in stats[k]} for k in stats}
    return dict(source="cal",policy=GRID[index],measurements=logs,avg=avg,work_units=256)


def choose():
    success("sparse",len(GRID))
    old=read(R/"tune/tune11_8.json")["result"]["avg"]
    tested=[read(R/f"sparse/challenge11_{j}.json")["result"]["avg"] for j in range(len(GRID))]
    i,loss=select11([*tested,old])
    selected=GRID[i]
    persist("sparse",dict(index=i,settings=selected,cost=loss,parent=digest(R/"strategy.json"),
                          script=digest(W/"src/tune11.py"),source="cal"))
    print("SELECTIVE",i,selected,loss,flush=True)


if __name__=="__main__":
    choose()
