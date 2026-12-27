"""Whole-slate, identical inputs comparison of grouped second-stage commands."""
import torch
from experiment import M,source,fork_table,BATCH,ACTIONS,STEPS
from trial import profile

@torch.no_grad()
def pilot(seed):
    m=M.mesh()
    data=[]
    for i in range(4):
        at=STEPS[i%2]
        _,_,c,f,_,_,on,pool,_,t,z,_,_=source(m,"bench",768+i*BATCH,at)
        data.append((m,c,z,t,f,pool,at,on))
    baseline={}
    trials=[]
    for count in (1,2,4,7):
        def run(i):
            ref,feedback,_=fork_table(*data[i],count=count)
            if count==1:baseline[i]=(ref.clone(),feedback.clone())
            else:
                a,b=baseline[i]
                assert torch.equal(ref,a) and torch.equal(feedback,b)
        s=profile(run,BATCH*len(ACTIONS),BATCH,1,3)
        trials.append(dict(count=count,exact=True,**s))
        print(count,s,flush=True)
    best=max(trials,key=lambda q:q["rate"])
    return dict(trials=trials,group=best["count"] if best["rate"]>1.03*trials[0]["rate"] else 1,
                work_units=sum(t["valid_cases"] for t in trials))
