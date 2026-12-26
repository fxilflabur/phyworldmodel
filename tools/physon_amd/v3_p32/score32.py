"""Per-family sufficient statistics for an independent sealed panel. No labels enter model call."""
from pathlib import Path
import math
import numpy as np
import torch

import core32 as C
import run32
from engine32 import forecast,Mode,user_inputs
from fit32 import restore

# One seed/architecture always compares both arms on one card using the same batch membership.
SCHEMES={
    "record":(False,"write",{}), "write":(True,"write",{}),
    "record_r":(False,"record",{}), "write_r":(True,"record",{}),
    "record_zero":(False,"zero",{}), "write_zero":(True,"zero",{}),
    "frame":(True,"write",dict(refresh=False)),
    "common":(True,"write",{}),
    "record_exact":(False,"write",dict(exact=True)), "write_exact":(True,"write",dict(exact=True)),
    "record_q":(False,"write",dict(refine=True)), "write_q":(True,"write",dict(refine=True)),
    "late_record":(False,"write",{}), "late_write":(True,"write",{})
}
TIMES=("before","at","after4","after8","after16","end")
FIELDS=("pos","vel","block","tp","fp","fn","nll_sum","active","cross_tp","cross_fp","cross_fn",
        "pred_fractures","observed_fractures","physical_removed","true_cc","actual_cc","ledger_cc",
        "cc_error","max_component_delta","pos_node95")
PAIRS=(("write","record"),("write_r","record_r"),("write","record_r"),("write_zero","record_zero"),
       ("write","frame"),("common","record"),("write","common"),("write","write_zero"),("write_q","record_q"),("write_q","write"),
       ("write_exact","record_exact"),("late_write","late_record"),("write","write_r"))


def connectivity(m,active):
    """Exact all-node connected components, using a monotone forest with pointer jumping."""
    b=active.shape[0]
    base=torch.arange(C.N,device=m.device)[None].expand(b,-1)
    lab=base.clone()
    for it in range(C.N):
        prev=lab
        low=torch.minimum(lab[:,m.s],lab[:,m.d])
        val=torch.where(active,low,C.N)
        a=lab.clone()
        a.scatter_reduce_(1,m.s.expand(b,-1),val,reduce="amin",include_self=True)
        a.scatter_reduce_(1,m.d.expand(b,-1),val,reduce="amin",include_self=True)
        lab=a.gather(1,a)
        if it>=4 and torch.equal(prev,lab):
            break
    else:
        raise RuntimeError("unresolved physical component")
    assert not ((lab[:,m.s]!=lab[:,m.d])&active).any()
    counts=torch.zeros_like(lab).scatter_add_(1,lab,torch.ones_like(lab))
    return (counts>0).sum(1),counts.amax(1)


def true_series(m,d,origin):
    t,mask,e=run32.checkpoints(d,origin)
    init=d["first"]>origin
    alive=d["first"][:,None,:]>t[:,:,None]
    b=len(t)
    cc,largest=connectivity(m,alive.flatten(0,1))
    cc0,largest0=connectivity(m,init)
    return dict(t=t,mask=mask,e=e,init=init,alive=alive,cc=cc.reshape(b,6),
                largest=largest.reshape(b,6),cc0=cc0[:,None].expand(-1,6),largest0=largest0[:,None].expand(-1,6))


def metrics(m,y,d,truth,at,commit,scale):
    t,mask,e=truth["t"],truth["mask"],truth["e"]
    b=len(t)
    ii=torch.arange(b,device=m.device)[:,None]
    actual=truth["init"][:,None,:]
    true_cut=~truth["alive"]&actual
    pred_live=y["first"][:,None,:]>t[...,None]
    pred_cut=actual&~pred_live
    tp=pred_cut&true_cut
    fp=pred_cut&~true_cut
    fn=true_cut&~pred_cut
    diff=y["x"][ii,t-at]-d["x"][ii,t]
    dist=diff.norm(dim=-1)
    speed=(y["v"][ii,t-at]-d["v"][ii,t]).norm(dim=-1).mean(-1)
    blocks=diff[:,:,m.block].mean(-2).norm(dim=-1).mean(-1)
    c=y["cum"][ii,t-at]*scale
    prob=(-torch.expm1(-c)).clamp(1.e-6,1-1.e-6)
    nll=(torch.where(true_cut,-prob.log(),-torch.log1p(-prob))*actual).double().sum(-1)
    nc,mx=connectivity(m,pred_live.flatten(0,1))
    ledger=nc.view(b,6)
    components=ledger if commit else truth["cc0"]
    largest=mx.view(b,6) if commit else truth["largest0"]
    pred=pred_cut.sum(-1)
    out=torch.stack((dist.mean(-1),speed,blocks,tp.sum(-1),fp.sum(-1),fn.sum(-1),nll,
          actual.sum(-1).expand(-1,6),tp[...,m.cross].sum(-1),fp[...,m.cross].sum(-1),fn[...,m.cross].sum(-1),
          pred,true_cut.sum(-1),pred if commit else torch.zeros_like(pred),truth["cc"],components,ledger,
          (components-truth["cc"]).abs(),(largest-truth["largest"]).abs()/C.N,torch.quantile(dist,.95,dim=-1)),2)
    hit=torch.where(y["first"]>at,y["first"],257).amin(1).long()
    assert torch.isfinite(out).all()
    return out.double().cpu().numpy(),hit.cpu().numpy()


def bundle(arm,seed):
    nets=restore(arm,seed)
    config=C.read_json(C.S/f"models/{arm}_{seed}.json")
    beta={k:v["beta"] for k,v in config["release"].items()}
    beta["zero"]=None
    return nets,config["settings"],beta


def evaluate_batch(m,nets,settings,beta,d,schemes,debug=False):
    result={}
    reports={}
    origins=sorted({C.LATE if key.startswith("late") else C.EARLY for key in schemes})
    truth={k:true_series(m,d,k) for k in origins}
    for origin in origins:
        result[f"target_{origin}"]=truth[origin]["e"].cpu().numpy()
        result[f"valid_{origin}"]=truth[origin]["mask"].cpu().numpy()
    result["mode"]=d["mode"].cpu().numpy()
    for name in schemes:
        commit,fit,flags=SCHEMES[name]
        mode=Mode(commit,**flags)
        origin=C.LATE if name.startswith("late") else C.EARLY
        t0=C.now()
        torch.cuda.reset_peak_memory_stats()
        ev1,ev2=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        ev1.record()
        prefix,drive=user_inputs(d,origin,mode.exact)
        cfg=dict(scale=2.,threshold=.55) if name=="common" else settings
        y=forecast(m,nets,prefix,drive,origin,mode,**cfg,beta=beta[fit])
        ev2.record()
        wall=C.now()-t0
        run32.validate(y)
        report=dict(n=len(d["x"]),wall_s=wall,gpu_ms=ev1.elapsed_time(ev2),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    residual=y["residual"].cpu().tolist(),violations=y["violations"].cpu().tolist(),
                    component_max=max(y["count"]),component_min=min(y["count"]),
                    first_tokens=y["count"][0],last_tokens=y["count"][-1],
                    active_refinements=int(y["active_refinements"]),finite=bool(y["finite"]))
        result[name],result[name+"_hit"]=metrics(m,y,d,truth[origin],origin,commit,cfg["scale"])
        if name in ("record","write"):
            # Diagnostic time course at physical frame boundaries, independent of event alignment.
            t=torch.arange(origin+4,257,4,device=m.device)
            xx=y["x"][:,4::4]-d["x"][:,t]
            vv=y["v"][:,4::4]-d["v"][:,t]
            alive0=d["first"]>origin
            truth_cut=alive0[:,None,:] & (d["first"][:,None,:]<=t[None,:,None])
            pred_cut=alive0[:,None,:] & (y["first"][:,None,:]<=t[None,:,None])
            result[name+"_timeline"]=torch.stack((xx.norm(dim=-1).mean(2),vv.norm(dim=-1).mean(2),
                         truth_cut.sum(2),pred_cut.sum(2),(truth_cut&pred_cut).sum(2)),2).cpu().numpy()
        report["score_s"]=C.now()-t0-wall
        reports[name]=report
        if not commit:
            assert (result[name][:,:,FIELDS.index("physical_removed")]==0).all()
        if debug:
            result[name+"_x"]=y["x"].clone()
        del y
    return result,reports


@torch.no_grad()
def evaluate(name,seed):
    if name=="diagCheck":
        return warmup(seed)
    import gate32
    lock=gate32.check_seal()
    panel=C.read_json(C.RECORDS/"panel.json")
    assert panel["freeze_hash"]==C.digest(C.RECORDS/"freeze.json")
    begin=C.now()
    arm=name[-1]
    nets,settings,beta=bundle(arm,seed)
    m=C.Mesh()
    if name.startswith("score"):
        schemes=["record","write","record_r","write_r","record_zero","write_zero","frame","common"]
    else:
        assert name.startswith("diag")
        schemes=["record_exact","write_exact","record_q","write_q","late_record","late_write"]
    if seed%2:
        schemes.reverse()
    setup=C.now()-begin
    results=[]
    records=[]
    for off in range(0,320,64):
        tick=C.now()
        d=run32.cohort("test",off,fields=run32.FIELDS+("mode","material_id"))
        assert torch.equal(d["material_id"],torch.arange(1190000+off,1190000+off+64,device=m.device))
        loaded=C.now()-tick
        # Rotate the first variant across batches to reduce cold-start asymmetry.
        if off==0:
            forecast(m,nets,*user_inputs(d,C.EARLY),C.EARLY,Mode(True),**settings,beta=beta["write"],stop=84)
            C.now()
        names=schemes[off//64:]+schemes[:off//64]
        result,rec=evaluate_batch(m,nets,settings,beta,d,names)
        results.append(result)
        records.append(dict(offset=off,load_s=loaded,branches=rec))
        print(name,seed,off+64,"of 320","elapsed",round(C.now()-begin,2),flush=True)
        del d
    stats={k:np.concatenate([x[k] for x in results]) for k in results[0]}
    path=C.S/f"stats/{name}_{seed}.npz"
    with path.open("xb") as out:
        np.savez_compressed(out,**stats)
    return dict(arm=arm,seed=seed,schemes=schemes,groups=records,setup_s=setup,total_s=C.now()-begin,
                stats_sha=C.digest(path),panel_sha=C.digest(C.RECORDS/"panel.json"),
                model_sha=lock["weights"][f"{arm}_{seed}.pt"],nominal=256,low=64,
                settings=settings,inputs="observed prefix plus announced servo only",oracle=False)

@torch.no_grad()
def warmup(seed):
    # Full scoring before locking the test, on a development subset only.
    assert not (C.RECORDS/"freeze.json").exists()
    m=C.Mesh()
    nets,settings,beta=bundle("D",seed)
    d=run32.cohort("dev",0,16,run32.FIELDS+("mode",))
    result,rep=evaluate_batch(m,nets,settings,beta,d,list(SCHEMES))
    # Check component sizes against the independent SciPy implementation on CPU.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    first=d["first"].cpu().numpy()
    ss,dd=m.s.cpu().numpy(),m.d.cpu().numpy()
    for i in range(16):
        for k in (76,128,256):
            alive=first[i]>k
            graph=coo_matrix((np.ones(int(alive.sum())),(ss[alive],dd[alive])),shape=(C.N,C.N))
            num,labels=connected_components(graph,directed=False,return_labels=True)
            cc,mx=connectivity(m,d["first"][i:i+1]>k)
            assert num==int(cc[0]) and np.bincount(labels).max()==int(mx[0])
    return dict(status="PASS",arm="D",dev_scenes=16,schemes=list(rep),component_parity=48,
                finite=all(bool(np.isfinite(v).all()) for v in result.values()),
                no_test=True,time={k:r["wall_s"] for k,r in rep.items()})
