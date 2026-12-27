"""C: independent controls and right-censored response scoring."""
import io, math
import numpy as np
import torch
import plate as P
from trial import SEEDS,RECORD,S,now,read,digest,save_rows,dump,locked,lock,utc
from memory import ARMS,History,public,effective,rule
from learn import strict

METHODS=(*ARMS,"variation","rule")
HORIZON=P.DEFAULT
BINS=16


def restore(seed,name,expected):
    src=S/"models"/f"{name}_{seed}.pt"
    assert digest(src)==expected[src.name]
    model=History().cuda()
    model.load_state_dict(torch.load(src,map_location="cpu",weights_only=True)["state"],strict=True)
    return model.requires_grad_(False).eval()


def estimates(m,view,seed,name,expected):
    if name in ("rule","variation"):
        return rule(m,view,name)
    net=restore(seed,name,expected)
    data=[]
    for j in torch.arange(len(view["live"]),device=m.device).split(384):
        data.append(net(m,public(view,j),name))
    return {k:torch.cat([z[k] for z in data]) for k in data[0]}


def model_manifest():
    files={}
    for seed in SEEDS:
        phase="c-fitdev" if seed<103 else "c-fit"
        item=read(RECORD/phase/f"fit_{seed}.json")["result"]
        assert item["batch"]==read(RECORD/"c-speed3/speed_101.json")["result"]["batch"]
        for f,h in item["weights"].items():
            assert digest(S/"models"/f)==h
            files[f]=h
    assert len(files)==40
    return files


def grouping(hit):
    # Categorical predicted first-break time including the no-break category.
    return (hit.to(torch.long)-1)//(HORIZON//BINS)


def binary(hit):
    return (hit[:,None]<=torch.arange(1,BINS+1,device=hit.device)[None]*(HORIZON//BINS)).float()


def reliability(y,t,law):
    pred=grouping(y["hit"])
    real=binary(t["hit"])
    vals=[]
    for j in range(4):
        member=(law==j).float()[:,None]
        mask=(torch.arange(BINS+1,device=real.device)[None]==pred[:,None]).float()*member
        # Equivalent of one additional observation at the within-law calibration rate.
        base=(real*member).sum(0)/member.sum()
        bins=(mask.T@real+base[None])/(mask.sum(0)[:,None]+1.)
        assert (torch.diff(bins,dim=1)>=0).all()
        vals.append(bins)
    return torch.stack(vals).cpu().numpy().tolist()


def concordance(t,y,a,b):
    ok=t[:,:,a]!=t[:,:,b]
    sign=(t[:,:,b]-t[:,:,a]).sign()
    guessed=(y[:,:,b]-y[:,:,a]).sign()
    acc=.5+.5*(sign*guessed).float()
    return ok.float(),acc*ok


def score(m,view,truth,pred,t,y,calibrated):
    n=len(view["live"])//24
    def group(v):return v.reshape(n,4,6)
    def avg(v):return group(v).double().mean(2)
    th,yh=group(t["hit"]),group(y["hit"])
    valid,right=concordance(th,yh,1,3)
    alt,win=concordance(th,yh,4,5)
    tk,tc=effective(view,truth)
    pk,pc=effective(view,pred)
    visible=view["live"]
    kerr=((tk-pk).abs()*visible).sum(1)/visible.sum(1)
    cerr=((tc-pc).abs()*visible).sum(1)/visible.sum(1)
    truth_cut=visible&~t["alive"]
    est_cut=visible&~y["alive"]
    rate=(binary(t["hit"])-calibrated).square().mean(1)
    # Fixed censor time. Error in restricted time, not imputed times past the horizon.
    clock=(th.clamp_max(HORIZON)-yh.clamp_max(HORIZON)).abs()/HORIZON
    xy=(y["x"]-t["x"]).norm(dim=-1).mean(-1)
    ve=(y["v"]-t["v"]).norm(dim=-1).mean(-1)
    ek=.5*(y["v"][:,-1].square().sum(-1).mean(-1)-t["v"][:,-1].square().sum(-1).mean(-1))
    def total(tensor):return group(tensor.sum(-1)).sum(2)
    q=dict(comparable=valid,ordered=right,censored=((th[:,:,1]>HORIZON)&(th[:,:,3]>HORIZON)),
           tied=((th[:,:,1]<=HORIZON)&(th[:,:,1]==th[:,:,3])),
           alt_valid=alt,alt_correct=win,alt_ties=(yh[:,:,4]==yh[:,:,5]),brier=avg(rate),
           one_first=th[:,:,1],six_first=th[:,:,3],pred1=yh[:,:,1],pred6=yh[:,:,3],
           hold_alarm=((th[:,:,0]>HORIZON)&(yh[:,:,0]<=HORIZON)),
           hold_fp=group((est_cut&~truth_cut).sum(1))[:,:,0],
           hold_shift=(yh[:,:,0]!=yh[:,:,1]),restricted_time=clock.mean(2),
           count=avg((t["count"]-y["count"]).float().abs().mean(1)),
           k_mae=avg(kerr),crit_mae=avg(cerr),slope=avg((t["slope"]-y["slope"]).abs()),
           force=avg((t["force"]-y["force"]).abs().mean(1)),
           tp=total(truth_cut&est_cut),fp=total(~truth_cut&est_cut),fn=total(truth_cut&~est_cut),
           pos=avg(xy[:,-1]),vel=avg(ve[:,-1]),mean_pos=avg(xy.mean(1)),mean_vel=avg(ve.mean(1)),
           ke=avg(ek.abs()),signed_ke=avg(ek))
    return q


def pairchecks(view,t):
    n=len(view["live"])//24
    r=view["r"].reshape(n,4,6,P.H,-1)
    cmd=view["control"].reshape(n,4,6,P.H)
    live=view["live"].reshape(n,4,6,-1)
    assert (live==live[:,:,:1]).all()
    assert torch.equal(cmd[:,:,4],cmd[:,:,5])
    assert (r[:,:,:,-2:]==0.).all()
    assert torch.equal(r[:,:,1].amax(2),r[:,:,3].amax(2))
    event=t["hit"].reshape(n,4,6)
    assert torch.equal(event[:,:,0],event[:,:,1])
    assert torch.equal(event[:,0,1],event[:,0,3])
    return dict(maximum_final_motion=0.,equal_peak=True,equal_graph=True,equal_command_alt=True,
                equal_event_hold=True,alt_peak_diff=float((r[:,:,4].amax(2)-r[:,:,5].amax(2)).abs().mean()))


def flatten(q,arm,seed,split,offset):
    cols=list(q)
    a=torch.stack([q[c].double() for c in cols],2).cpu().numpy()
    assert np.isfinite(a).all()
    return [dict(split=split,case=i+offset,seed=seed,law=P.LAWS[j],arm=arm,
                 **dict(zip(cols,a[i,j].tolist()))) for i in range(len(a)) for j in range(4)]


@torch.no_grad()
def run(index,cal=False,precheck=False):
    strict()
    m=P.Plate()
    if cal:
        files=model_manifest()
        seed=101+index
        assert seed in SEEDS
        split,offset="cal",0
    elif precheck:
        files={}
        for s in SEEDS[:2]:files.update(read(RECORD/f"c-fitdev/fit_{s}.json")["result"]["weights"])
        seed=101+index
        split,offset="dev",0
    else:
        cfg=locked()
        files=read(RECORD/"lock.json")["weights"]
        seed=SEEDS[index//5]
        split,offset=("test",64*(index%5)) if index%5<4 else ("low",0)
    t0=now()
    view,truth=P.expand(m,P.source(m,split,offset,64))
    law=(torch.arange(64*24,device=m.device)//6)%4
    t=P.probe(m,view,truth)
    checks=pairchecks(view,t)
    numerics=None
    if seed==101:
        refined=P.probe(m,view,truth,2*HORIZON)
        gap=(t["hit"].clamp_max(HORIZON)-refined["hit"].clamp_max(2*HORIZON)/2.).abs()/HORIZON
        same=((refined["hit"]>2*HORIZON)==(t["hit"]>HORIZON))
        a=refined["hit"].reshape(64,4,6)[:,2:,1:4:2].diff(dim=2).sign()
        b=t["hit"].reshape(64,4,6)[:,2:,1:4:2].diff(dim=2).sign()
        numerics=dict(p95=float(torch.quantile(gap,.95)),mean=float(gap.mean()),flips=int((~same).sum()),
                      changed_order=int((a!=b).sum()),total=len(gap),pairs=a.numel())
    prep=now()-t0
    rows=[];rates={};times=[];residual=[float(t["residual"].max())]
    if not (cal or precheck):
        table=RECORD/f"calibrate_{seed}.json"
        assert digest(table)==cfg["calibration"][str(seed)]
        rates=read(table)
    methods=list(ARMS)+(["variation","rule"] if seed==101 else [])
    for arm in methods:
        start=now()
        pred=estimates(m,view,seed,arm,files)
        elapsed=now()-start
        y=P.probe(m,view,pred)
        secs=now()-start-elapsed
        if cal or precheck:
            rates[arm]=reliability(y,t,law)
        bins=torch.tensor(rates[arm],device=m.device)
        score_cdf=bins[law,grouping(y["hit"])]
        q=score(m,view,truth,pred,t,y,score_cdf)
        if arm in ("peak","current"):
            assert torch.equal(q["pred1"],q["pred6"])
        if arm=="command":assert q["alt_ties"].all()
        rows+=flatten(q,arm,seed,split,offset)
        dt=now()-start
        times.append(dict(name=arm,load_encode=elapsed,probe=secs,score=dt-elapsed-secs,n=64*24,total=dt))
        residual.append(float(y["residual"].max()))
        v=q["comparable"][:,2:].sum()
        print(seed,split,offset,arm,float(q["ordered"][:,2:].sum()/v.clamp_min(1)),float(q["brier"].mean()),round(dt,2),flush=True)
    name="cal" if cal else "dry" if precheck else "confirm"
    result=save_rows(name+"_"+str(index),rows)
    if cal:result["calibration"]=dump(RECORD/f"calibrate_{seed}.json",rates)
    return dict(**result,work_units=64*24*len(methods),reference_units=64*24*(1+(seed==101)),
                checks=checks,timings=times,physics=max(residual),violations=0,numerics=numerics,
                seed=seed,split=split,prep_s=prep,elapsed=now()-t0)
