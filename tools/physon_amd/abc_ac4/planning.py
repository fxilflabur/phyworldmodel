"""Terminal action decisions for an arbitrary causal prefix, with uncertainty from shared hypotheses."""
import torch
from torch.nn import functional as F
from trial import RECORD,read,now,digest,W,SEEDS,inherited
from analysis_shared import details
from belief import load_model,public_inputs,estimate,parts
from atlas import load_atlas,hashes
from bank import load
from parent import EXPECTED
from mission import G,allowed,requests,cost_outcomes,real_costs

OPTIONS=((1.,0.),(.5,0.),(1.,.1),(.5,.1),(1.,.25),(.5,.25))
TRAIN=3072
DEV=256


def shared():
    rec=read(RECORD/"receipt.json")
    assert inherited()=={**EXPECTED,**rec["weights"]}
    for f in ("plate.py","grip.py","apparatus.py","perception.py","bank.py","belief.py","atlas.py"):
        assert digest(W/"src"/f)==rec["program"]["src/"+f],f
    return rec["weights"]


def model(seed,label="posterior"):return load_model(label,seed,shared())


def risk_features(tape):
    # Each row is a public prior hypothesis; there is no current specimen in this table.
    result=[]
    for row in tape:
        y=cost_outcomes(row[:,None]).squeeze(2)
        # Two budgets use the same unmasked payoffs.
        result.append(y[:,::2].flatten(1))
    a=torch.stack(result)
    return torch.cat([a,a.square()],2)


def proxy_cost(y):
    return cost_outcomes(y[:,None]).squeeze(2)


def consequences(est,keys,moments):
    w=est["w"]
    avg=proxy_cost(est["y"])
    prior=proxy_cost(est["base"])
    out=avg.new_empty(len(w),moments.shape[2])
    for i,ix in parts(keys,512):
        rows=w[ix]
        p=F.pad(rows,(0,0,0,512-len(rows))) if len(rows)<512 else rows
        out[ix]=(p@moments[i])[:len(ix)]
    mean,second=out.chunk(2,1)
    sd=(second-mean.square()).clamp_min(0.).sqrt()
    repeat=lambda x:x.view(len(w),G//2,32).repeat_interleave(2,1)
    return avg,(repeat(mean)-prior).clamp_min(0.),repeat(sd)


def risk_score(terms,q):
    value,gap,spread=terms
    cost=value+q[0]*gap+q[1]*spread
    return cost.masked_fill(~allowed(cost.device)[None],1.e5)


def indexed(x,goal):
    return x[torch.arange(len(x),device=x.device),goal]


def summarize(est,values,pay):
    # For a given prefix only, pass the posterior state and the status of this decision to the policy.
    cheapest,order=pay.topk(2,2,largest=False)
    action=order[:,:,0]
    def take(t):return t.gather(2,action[...,None]).squeeze(2)
    mean,gap,uncertainty=values
    zone=F.one_hot(action%16//4,4).float()
    desc=torch.stack([take(mean)*4.,take(gap)*10.,take(uncertainty)*5.,cheapest[...,0]*4.,
                     (cheapest[...,1]-cheapest[...,0]).clamp_max(.4)*5.,(action%4)/3.,(action>=16).float()],2)
    materials=torch.cat([(est["mean"]-1.)*5.,est["std"]*5.],2).flatten(1)
    return torch.cat((desc,zone,materials[:,None].expand(-1,G,-1)),2)


def by_slate(y,n):
    return y.view(n,37,G,*y.shape[2:]).transpose(1,2)


@torch.no_grad()
def estimate_rows(w,tape,z,width,mode="posterior"):
    g,s,index=public_inputs(z["geo"],z["read"],width)
    est=estimate(w,tape,g,s,index,mode)
    return est,s,index


@torch.no_grad()
def calibration(seed):
    t=now()
    w=model(seed);tape=load_atlas(hashes())
    moments=risk_features(tape)
    z=load("calstop",DEV)
    est,_,index=estimate_rows(w,tape,z,8)
    base=consequences(est,index,moments)
    a=[by_slate(risk_score(base,p).argmin(2),DEV) for p in OPTIONS]
    actual=real_costs(z)
    cost=[]
    for i in a:
        value=actual.gather(-1,i[...,None]).squeeze(-1)
        cost.append([float(x.mean()) for x in (value[:,:,0],value[:,:,1:7],value[:,:,7:])])
    return dict(cost=cost,options=OPTIONS,wall_s=now()-t,work_units=DEV*37*G*len(OPTIONS))


def chosen():
    rows=[z["cost"] for z in details(RECORD,"j-price2")]
    assert len(rows)==8
    prices=torch.tensor(rows,dtype=torch.float64).mean((0,2))
    return OPTIONS[int(prices.argmin())],prices.tolist()


@torch.no_grad()
def policy_set(w,tape,moments,q,split,n):
    records=load(split,n)
    accum=[]
    for j in range(0,n,128):
        z={k:v[j:j+128] for k,v in records.items()}
        b=len(z["geo"])
        est,signals,index=estimate_rows(w,tape,z,8)
        x=consequences(est,index,moments)
        cost=risk_score(x,q)
        decision=by_slate(cost.argmin(2),b)
        summaries=by_slate(summarize(est,x,cost),b)[:,:,:7]
        # Root sees empty evidence. The other six rows are alternative, never simultaneous, first observations.
        s=signals.view(b,37,2,22)[:,:7,0]
        features=torch.cat((summaries,s[:,None].expand(-1,G,-1,-1)),3)
        y=real_costs(z).gather(-1,decision[...,None]).squeeze(-1)
        accum.append((z["geo"].repeat_interleave(G,0),requests(cost.device).repeat(b,1),
                      features.flatten(0,1),y.flatten(0,1)))
    tensors=tuple(torch.cat(xs) for xs in zip(*accum))
    assert all(x.isfinite().all() for x in tensors)
    return tensors
