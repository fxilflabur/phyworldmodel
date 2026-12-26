"""Sealed test scoring, independent scene-based summaries, and real sparse inference."""
import time
import numpy as np
import torch
import torch.nn.functional as F
import coarse
import fine
import motion
import policy
from common import (W,S,SEEDS,H,CENTER,RATES,LABELS,POLICIES,pack,digest,now,k_counts,read_json,save_json)


def block_curves(router,hidden,base,exact,rank,seed):
    """Sufficient statistics for global, scene-paired metrics, without exporting labels."""
    device=hidden.device
    gen=torch.Generator(device=device).manual_seed(seed*827+911)
    n=hidden.shape[0]
    rb=torch.rand((32,n,36),generator=gen,device=device)
    order=torch.argsort(rb,-1)
    randpos=torch.empty_like(order)
    randpos.scatter_(2,order,torch.arange(36,device=device).expand_as(order))
    gain=base[...,4]-exact[...,4]
    out=[]
    masks=[]
    for rate in RATES:
        k=torch.as_tensor(k_counts(n,rate),device=device)
        ml,point,_=router(hidden,k/36.)
        ranks=dict(learned=ml,pointwise=point,strain_abs=rank[...,0],strain_active=rank[...,1],
                   entropy=base[...,5],oracle=gain)
        sel={key:policy.select(v,k).float() for key,v in ranks.items()}
        sel["random"]=(randpos<k[None,:,None]).float().mean(0)
        controls=[]
        for name in POLICIES:
            m=sel[name]
            assert torch.equal(m.sum(1),k.float())
            val=(base.double()+(exact.double()-base.double())*m[...,None]).sum(1)
            # Compare the cost of each policy, at the same per-origin K.
            controls.append(val[:,:5])
        vals=torch.stack(controls,dim=1)
        assert (vals[...,4]>=vals[:,POLICIES.index("oracle"),4:5]-1e-7).all()
        if rate in (0.,1.):
            assert (vals==vals[:,:1]).all()
        out.append(vals)
        masks.append(sel["learned"].bool())
    curves=torch.stack(out,dim=1)
    assert torch.isfinite(curves).all()
    return curves.reshape(-1,8,len(RATES),len(POLICIES),5).cpu().numpy(),torch.stack(masks,dim=1)


def calibrated_summary(labels,z,params):
    y=labels.cpu().numpy()
    val=z.float()*params["scale"]+params["bias"]
    return fine.stats(y,val.cpu().numpy(),params["threshold"])


@torch.no_grad()
def evaluate(seed):
    t0=now()
    a=coarse.evaluate(seed)
    motion_metrics=motion.score(seed)
    dyn_t=now()
    p,par=fine.setup_data()
    ctx=fine.load_context(seed)
    d=fine.materialize(p,par,"test",ctx)
    center=torch.where(p["center_bond_mask"])[0].cuda()
    active,y,base=fine.center_data(d,center)
    assert int(active.sum())==3481234
    test={}
    for arm in ("FL","FC"):
        net,cal=fine.fitted(arm,seed,p)
        fine_logits=fine.logits(net,d,center)
        test[arm]=calibrated_summary(y[active],fine_logits[active],cal["fine"])
    test["strain"]=calibrated_summary(y[active],base[active],cal["base"])
    # FC is fixed a priori, regardless of the test ranking.
    base_stats=policy.block_metrics(base,y,active,cal["base"])
    fine_stats=policy.block_metrics(fine_logits,y,active,cal["fine"])
    rank=pack(S/"data/coarse.pt")["ranks"][870:].view(-1,36,2).cuda()
    router=policy.fitted(seed)
    hidden=d["ctx"].reshape(-1,36,96)
    curves,mask=block_curves(router,hidden,base_stats,fine_stats,rank,seed)
    assert curves.shape==(154,8,7,7,5)
    assert np.allclose(curves[:,:,:,:,3].sum((0,1)),3481234)
    np.savez_compressed(S/"stats"/f"allocation_{seed}.npz",curves=curves)
    t1=now()
    digests={k:digest(S/"stats"/f"{k}_{seed}.npz") for k in ("allocation","motion","dynamics")}
    return dict(seed=seed,coarse=a,motion=motion_metrics,fine=test,dynamics_s=dyn_t-t0,
                fine_and_policy_s=t1-dyn_t,calls_per_budget=mask.sum((0,2)).tolist(),
                eval_patches=len(d["nx"]),positive=int(y[active].sum()),digests=digests)

def check_lock(seed):
    seals=read_json(W/"records/seal.json")
    for f,sha in seals["artifacts"].items():
        if f.endswith(f"_{seed}.pt") or f.endswith(f"_{seed}.json"):
            assert digest(S/"models"/f)==sha,f
    assert digest(S/"work"/f"context_{seed}.pt")==seals["contexts"][str(seed)]


def execute(arm,seed,graph):
    check_lock(seed)
    if arm=="evaluate":
        return evaluate(seed)
    if arm=="measure":
        import stream
        return stream.run(seed)
    raise ValueError(arm)
