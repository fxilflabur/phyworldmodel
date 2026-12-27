"""Actual per-sheet budget use and policy calibration on new non-test material IDs."""
from gate32 import R
import numpy as np
from import20 import models,previous_lock,timed,sheets20
from parents20 import packets,prior_view
from fork17 import stop,resume
from policy20 import branch
from testplane20 import compact,sums,METRICS
from safe20 import fork


def evaluate(task,index):
    if task=="probe":
        group="dev"
        j=index
        seed=101
        options=[(2.5,.55,.60,1.,.15,4),(2.0,.4,.70,1.,.10,2),(2.5,.30,.85,1.,.05,4)]
        assert 0<=j<4
    else:
        from margin20 import trial
        group="cal"
        j,seed,options=trial(task,index)
    policy=previous_lock()["policy"]
    model=models("P",seed)
    d=sheets20.sheet(group,64*j)
    m=model[0]
    cols=[]
    for mode in ("X","XB"):
        prefix=stop(model,prior_view(d),packets(m,d,mode=="XB"))
        anchor=compact(m,resume(model,prefix,"LATCH",policy["old"]),d)
        old=compact(m,resume(model,prefix,"kv",policy["old"]),d)
        first=compact(m,branch(prefix,model[-1],policy["plane"]),d)
        rows=[]
        for i,params in enumerate(options):
            y,cost=timed(lambda:fork(prefix,model[-1],params),64)
            v=compact(m,y,d)
            trace=y["allowance"].cpu().numpy()
            rows.append(dict(params=params,values=v.tolist(),scores=sums(v,anchor),cost=cost,
                        ratio=np.quantile(trace[...,2],[.1,.5,.9]).tolist(),
                        expected=np.quantile(trace[...,3],[.1,.5,.9]).tolist(),
                        last=np.quantile(trace[:,-1,3],[.1,.5,.9]).tolist()))
            del y
        assert prefix.frame==48 and not prefix.record
        cols.append(dict(mode=mode,baseline=anchor.tolist(),old=old.tolist(),first=first.tolist(),rows=rows))
    return dict(source=group,seed=seed,block=j,columns=METRICS,conditions=cols,work_units=128*(len(options)+3))
