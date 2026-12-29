"""Sealed evaluation. Neither 96-step survival nor unseen future outcomes enter choose()."""
import numpy as np
import torch
import sys
from baseS import boot,HOME,SEEDS,watch,claim,acquire,jsonwrite,sha
from fitS import model
from ruleS import route,probabilities,errors
from calibrateS import predict
from sealS import PLAN,unlock


def choose(net,x,policy):
    forecast,cost=predict(net,x)
    votes=x["votes"].cpu().numpy().astype(np.float64)
    marginal=probabilities(votes,forecast,policy["event_rule"])
    index=route(cost,policy["physical_rule"])
    return index,cost,forecast,votes,marginal


def evaluate(app,models,net,shown,truth,policy):
    from featuresS import project,targets
    predicted,paths,x,idx,sharp=project(app,shown,models)
    action,risk,pr,votes,prob=choose(net,x,policy)
    m=shown[4]
    y,report=targets(m,predicted,paths,idx,truth)
    labels={k:v.cpu().numpy().astype(np.float64) for k,v in y.items()}
    z=errors(labels,votes,pr,policy["event_rule"])
    rows={k:v for k,v in labels.items() if k not in ("eligible","actual","state_cost")}
    rows.update(z,choice=action,risk=risk,weights=predicted["weights"].cpu().numpy(),sharp=sharp.cpu().numpy(),
                costs=predicted["costs"].cpu().numpy(),covered=labels["actual"].sum(1),
                candidate_alive=labels["eligible"].sum(1))
    states=predicted["bank"]
    rows["different"]=torch.stack([
        (s["state"]["x"]!=states[2]["state"]["x"]).flatten(1).any(1)
        |(s["state"]["live"]!=states[2]["state"]["live"]).any(1)
        |(s["z"]["material"]!=states[2]["z"]["material"]).any(1) for s in states
    ],1).cpu().numpy()
    # A second direct sum over all target bonds checks the compact score representation.
    region=m.b<m.bound
    t=truth["first"][:,region]
    b=torch.stack([q["first"][:,region] for q in paths],2)
    votes_all=((b>96)&(b<=160)).double()
    baseline=votes_all@torch.as_tensor(policy["event_rule"]["fixed"],device=t.device,dtype=torch.float64)
    actual=((t>96)&(t<=160)).double()
    for key,p,mask in (("conditional",prob[1],t>96),("all",prob[2],torch.ones_like(t))):
        mix=baseline.scatter(1,idx,torch.as_tensor(p,device=t.device))
        direct=((mix-actual).square()*mask).sum(1)
        assert np.allclose(direct.cpu().numpy(),z[key+"_sse"],atol=1.e-8,rtol=1.e-8)
    assert all(np.isfinite(v).all() for v in rows.values())
    report["direct_verified"]=True
    return rows,report


@torch.no_grad()
def main():
    digest=sys.argv[1]
    with watch("load"):
        rule=unlock(digest)
        apps,nets=boot()
        risk={s:model(s,rule["weights"][f"model_{s}.pt"]) for s in SEEDS}
        from common import save
    for stage,panel,condition,j,n in claim("risk_eval",[(f"{w[1]}_{w[3]}",w) for w in PLAN]):
        key=f"{panel}_{j}"
        with watch("acquire",2*n,task=key):
            shown,ref,_=acquire(apps[101],stage,panel,condition,j,n)
            truth=ref.finish()
        rows=[]
        audits=[]
        for s in SEEDS:
            with watch("forecast",2*n,task=key,seed=s,batch=2*n,branches=4):
                d,report=evaluate(apps[s],nets[s],risk[s],shown,truth,rule)
            rows.append(d)
            audits.append(dict(seed=s,**report))
        with watch("write",2*n*8,task=key):
            path=HOME/"scores"/(key+".npz")
            save(path,{k:np.stack([row[k] for row in rows]) for k in rows[0]})
            jsonwrite(path.with_suffix(".json"),dict(task=key,seal=digest,sha=sha(path),reports=audits))
        print("DONE",key,flush=True)


if __name__=="__main__":
    main()
