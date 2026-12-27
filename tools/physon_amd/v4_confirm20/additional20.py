"""Non-test comparison of the one-step projection and feedback from a causal control trajectory."""
from gate32 import R,read,persist,success
from import20 import models,previous_lock,timed,sheets20
from parents20 import packets,prior_view
from fork17 import stop,resume
from policy20 import branch
from testplane20 import compact,METRICS
from matched20 import adjusted
import numpy as np

def evaluate(index):
    from constrained20 import route,GRID
    seed,j=route(index)
    model=models("P",seed)
    d=sheets20.sheet("fit",64*j)
    opt=previous_lock()["policy"]
    params=read(R/"costs.json")["params"]
    rows=[]
    view=prior_view(d)
    for k in ("X","XB"):
        seq=packets(model[0],d,k=="XB")
        prefix=stop(model,view,seq)
        ref=resume(model,prefix,"LATCH",opt["old"])
        score=lambda y:compact(model[0],y,d).tolist()
        t=score(ref)
        previous=score(resume(model,prefix,"kv",opt["old"]))
        base=score(branch(prefix,model[-1],opt["plane"]))
        z=[]
        for i,candidate in enumerate(GRID):
            y=adjusted(prefix,model[-1],candidate,ref)
            z.append(score(y))
            del y
        rows.append(dict(mode=k,baseline=t,old=previous,parent=base,scores=z))
        del ref
    return dict(source="fit",seed=seed,block=j,columns=METRICS,observations=rows,
                work_units=128*(len(GRID)+3))
