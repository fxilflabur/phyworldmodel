"""Pure NumPy calibration, prediction rules, and reference-only uncertainty assessment."""
import itertools
import math
import numpy as np

PRIOR=np.asarray((.15,.45,.20,.20))
LEVELS=(0.,.25,.50,.75,1.)


def route(pred,rule):
    n=len(pred)
    if rule is None:
        return np.full(n,2,np.int64)
    support,position,weight=rule
    diff=pred-pred[:,2:3]
    p,d,l,s=diff.transpose(2,0,1)
    score=p+weight*(d+l)+.03*s
    available=(s<=support)&(p<=position)
    ranked=np.where(available,score,np.inf)
    return np.where(ranked.min(1)<0.,ranked.argmin(1),2)


def diagnostics(y,idx):
    values={k:y[k][np.arange(len(idx)),idx] for k in ("position","support","dynamic","leakage","tp","pred","truth")}
    out={k:float(v.mean()) for k,v in values.items()}
    out["tail"]=float(np.sort(values["support"])[-math.ceil(len(idx)*.1):].mean())
    out["f1"]=2.*out["tp"]/(out["pred"]+out["truth"])
    out["counts"]=np.bincount(idx,minlength=4).tolist()
    return out


def state_grid(y,pred):
    base=diagnostics(y,route(pred,None))
    grid=list(itertools.product((0.,.03,.08,.15),(0.,.03,.08),(0.,.05,.15,.30)))
    trials=[]
    for rule in (None,*grid):
        d=diagnostics(y,route(pred,rule))
        diff=lambda k:d[k]/base[k]-1.
        score=(diff("position")+.12*(diff("leakage")+diff("dynamic"))+
               2.*max(0.,diff("support")-.05)+2.*max(0.,diff("tail")-.05)+
               max(0.,base["f1"]-d["f1"]-.005))
        trials.append(dict(rule=rule,score=score,performance=d))
    return min(trials,key=lambda t:t["score"])["rule"],trials


def fixed_grid(gram):
    rows=[PRIOR,np.full(4,.25)]
    rows.extend(np.asarray(x)/10. for x in itertools.product(range(11),repeat=4) if sum(x)==10)
    matrix=np.stack(rows)
    total=gram.sum(0,dtype=np.float64)
    losses=np.einsum("ni,ij,nj->n",matrix,total,matrix)
    return matrix[losses.argmin()].tolist(),total.tolist()


def probabilities(votes,model,rule):
    base=votes@np.asarray(rule["fixed"],dtype=np.float64)
    ratio=rule["alpha"]
    cond,live=model.transpose(2,0,1)
    return base,(1.-ratio)*base+ratio*cond,(1.-ratio)*base+ratio*cond*live


def gram_cost(z,w):
    return np.einsum("...i,...ij,...j->...",w,z,w)


def errors(y,votes,model,rule):
    base,cond,unc=probabilities(votes,model,rule)
    actual=y["actual"].astype(np.float64)
    valid=y["eligible"].astype(np.float64)
    out={}
    for prefix,matrix,mask,p in (("conditional",y["gram"],valid,cond),("all",y["unfiltered"],1.,unc)):
        benchmark=gram_cost(matrix,np.asarray(rule["fixed"]))
        old=(((base-actual)**2)*mask).sum(1)
        new=(((p-actual)**2)*mask).sum(1)
        assert np.all(benchmark-old>=-1.e-7)
        out[prefix+"_base"]=old
        out[prefix+"_new"]=new
        out[prefix+"_sse"]=benchmark-old+new
    return out


def event_grid(y,votes,model):
    fixed,total=fixed_grid(y["gram"])
    rows=[]
    for alpha in LEVELS:
        rule=dict(fixed=fixed,alpha=alpha)
        z=errors(y,votes,model,rule)
        rows.append(dict(alpha=alpha,conditional=float(z["conditional_sse"].sum()/y["valid"].sum()),
                         unconditional=float(z["all_sse"].sum()/y["total"].sum())))
    best=min(rows,key=lambda r:r["conditional"])
    return dict(fixed=fixed,alpha=best["alpha"]),dict(matrix=total,trials=rows)
