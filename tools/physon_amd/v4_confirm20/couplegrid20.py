"""Non-test comparison of the one-step projection and feedback from a causal control trajectory."""
from gate32 import R,read,persist,success
from import20 import models,previous_lock,timed,sheets20
from parents20 import packets,prior_view
from fork17 import stop,resume
from policy20 import branch
from testplane20 import compact,METRICS
from safe20 import fork
from matched20 import adjusted
import numpy as np

OPTIONS=[(s,b,t,c,.15,4) for s in (1.45,2.4) for b in (.58,.65,.72) for t in (.05,.105) for c in (.65,1.35)]
OPTIONS+=[(1.75,b,.07,1.,h,2) for h in (.03,.27) for b in (.61,.68)]


def evaluate(index):
    assert 0<=index<16
    seed=104+index//8
    j=index%8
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
        z=[score(fork(prefix,model[-1],params))]
        for i,candidate in enumerate(OPTIONS):
            y=adjusted(prefix,model[-1],candidate,ref)
            z.append(score(y))
            del y
        rows.append(dict(mode=k,baseline=t,old=previous,parent=base,scores=z))
        del ref
    return dict(source="fit",seed=seed,block=j,columns=METRICS,observations=rows,
                work_units=128*(len(OPTIONS)+4))


def choose():
    from margin20 import grade
    success("paired0",1)
    success("paired1",15)
    data=[read(R/("paired0" if not i else "paired1")/f"matchedP_{i}.json")["result"] for i in range(16)]
    original=read(R/"costs.json")["params"]
    controls=[["project",original]]+[["paired",list(o)] for o in OPTIONS]
    ranking=[]
    for i,params in enumerate(controls):
        scores={}
        loss=0.
        utility=0.
        for typ in ("X","XB"):
            for pressure in (False,True):
                rows=[]
                for j in range(8):
                    if pressure!=(j%3==2):
                        continue
                    q=[v for d in data if d["block"]==j for v in d["observations"] if v["mode"]==typ]
                    vals=[np.mean([r[k] for r in q],0) for k in ("baseline","old","parent")]
                    rows.append([*vals,np.mean([r["scores"][i] for r in q],0)])
                ref,old,prior,new=map(np.concatenate,zip(*rows))
                a,b,c=[grade(z,ref) for z in (new,old,prior)]
                a["gain"]=a["both"]-b["both"]
                a["delta"]=a["both"]-c["both"]
                a["tail"]=a["over"]-b["over"]
                scores[typ+str(int(pressure))]=a
                g=(.12 if pressure else 1.)
                penalties=[(a["force"]-.948)/.016,(a["support"]-1.04)/.03,(a["impulse"]-.995)/.04,
                           (a["lost_window"]-1.04)/.04,(a["pos"]-1.019)/.02,(a["kinetic"]-1.04)/.04,
                           (-a["f1"]-.009)/.01,(.132-a["gain"])/.085,(a["tail"]+.05)/.12]
                loss+=g*sum(max(0.,p)**2 for p in penalties)
                utility+=g*(2.*a["both"]-.25*a["over"]-.5*a["impulse"]-.28*a["support"])
        ranking.append(dict(choice=params,score=utility-loss,scores=scores))
    winner=max(ranking,key=lambda row:row["score"])
    persist("feedback",dict(source="fit",candidates=ranking,best=winner["choice"]))
    print("FEEDBACK",winner,flush=True)


if __name__=="__main__":
    choose()
