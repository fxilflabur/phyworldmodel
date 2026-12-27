"""Calibration and disjoint material-transfer scoring. All transient reference fields remain local."""
import numpy as np
import torch
import fcntl
from trial import now,dump,save_rows,RECORD,read,digest,lock,locked,SEEDS,utc,S
from plate import Plate
from solver import probe
from learn import start
import teacher
from predict import PRIMARY,FIXED,GRID,check_models,estimate
from analysis_shared import records,details

SPLITS={"test":256,"place":256,"width":128,"both":128,"low":64}
PANELS=[(s,i) for s,n in SPLITS.items() for i in range(0,n,64)]
T=256
BINS=16


def timing(y,steps=T):
    return y["hit"].clamp_max(steps).float()/steps


def indicator(y):
    return (y["hit"][:,None]<=torch.arange(1,17,device="cuda")[None]*16).float()


def bin_id(y):
    return (y["hit"].long()-1)//16


def calibration(t,y):
    hot=(torch.arange(17,device="cuda")[None]==bin_id(y)[:,None]).float()
    label=indicator(t)
    values=(hot.T@label+label.mean(0))/(hot.sum(0)[:,None]+1.)
    assert (values.diff(dim=1)>=0.).all()
    return values.tolist()


def outcome(v,t,y,prob,half,deep):
    def group(a):return a.reshape(-1,6)
    def avg(a):return group(a).double().mean(1)
    def count(a):return group(a.sum(1)).sum(1)
    true=v["live"]&~t["alive"]
    est=v["live"]&~y["alive"]
    hit,pred=group(t["hit"]),group(y["hit"])
    pos=(t["x"]-y["x"]).norm(dim=-1).mean(-1)
    vel=(t["v"]-y["v"]).norm(dim=-1).mean(-1)
    delta=.5*(y["v"].square()-t["v"].square()).sum(-1).mean(-1)
    q=dict(life=avg((timing(y)-timing(t)).abs()),bias=avg(timing(y)-timing(t)),
           brier=avg((prob-indicator(t)).square().mean(1)),
           pos=avg(pos[:,-1]),vel=avg(vel[:,-1]),mean_pos=avg(pos.mean(1)),mean_vel=avg(vel.mean(1)),
           ke=avg(delta[:,-1].abs()),signed_ke=avg(delta[:,-1]),ke_path=avg(delta.abs().mean(1)),
           force=avg((t["force"]-y["force"]).abs().mean(1)),slope=avg((t["slope"]-y["slope"]).abs()),
           tp=count(true&est),fp=count(~true&est),fn=count(true&~est),
           event_fp=avg(((t["hit"]>T)&(y["hit"]<=T)).float()),event_fn=avg(((t["hit"]<=T)&(y["hit"]>T)).float()),
           censored=avg((t["hit"]>T).float()),pred_censored=avg((y["hit"]>T).float()),
           hold_shift=(pred[:,0]!=pred[:,1]),hold_true=(hit[:,0]!=hit[:,1]))
    for a,b,code in ((4,5,"local"),(1,3,"once"),(2,4,"order")):
        actual=(hit[:,a]-hit[:,b]).sign()
        answer=(pred[:,a]-pred[:,b]).sign()
        eligible=actual!=0
        q[code+"_n"]=eligible
        q[code+"_score"]=(.5+.5*actual*answer)*eligible
        q[code+"_false"]=(~eligible)&(answer!=0)
        q[code+"_tie"]=answer==0
    if half is not None:
        for ref,steps in ((half,512),(deep,1024)):
            if ref is None:continue
            r=group(ref["hit"])
            truth=(r[:,4]-r[:,5]).sign()
            original=(hit[:,4]-hit[:,5]).sign()
            q["change"+str(steps)]=(original!=truth)
            q["flips"+str(steps)]=((hit>T)!=(r>steps)).sum(1)
            q["resolution"+str(steps)]=avg((timing(t)-timing(ref,steps)).abs())
    return q


def flatten(q,method,seed,split,offset):
    values=torch.stack([v.double() for v in q.values()],1).cpu().numpy()
    assert np.isfinite(values).all()
    return [dict(arm=method,seed=seed,case=i+offset,split=split,**dict(zip(q,row.tolist()))) for i,row in enumerate(values)]


@torch.no_grad()
def sweep(seed):
    start()
    m=Plate()
    v,r=teacher.observe(m,"cal",0,64)
    t=probe(m,v,r,reference=True)
    scores={}
    ti=now()
    for label,coef in GRID.items():
        y=probe(m,v,estimate(m,v,"variation",seed,{},coef))
        scores[label]=dict(life=float((timing(t)-timing(y)).abs().mean()),force=float((t["force"]-y["force"]).abs().mean()))
    name=min(scores,key=lambda k:(scores[k]["life"],scores[k]["force"],k))
    print("variation",name,scores[name],flush=True)
    return dict(chosen=name,grid=scores,params=GRID[name],elapsed=now()-ti,work_units=len(GRID)*384,reference_units=384)


def refine_once(m,v,r,t,split,offset):
    """Independent scoring cache. Never used by the predictor."""
    fname=S/"stats"/f"resolution_{split}_{offset}.npz"
    counted=0
    with fname.with_suffix(".lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not fname.is_file():
            steps=(256,512,1024) if split in ("test","place") else (256,512)
            items={"t256":t["hit"].cpu().numpy()}
            for n in steps[1:]:
                items["t"+str(n)]=probe(m,v,r,n,reference=True)["hit"].cpu().numpy()
                counted+=384
            with fname.open("xb") as out:np.savez_compressed(out,**items)
        with np.load(fname,allow_pickle=False) as data:
            cache={k:{"hit":torch.as_tensor(data[k],device=m.device)} for k in data.files}
        assert torch.equal(cache["t256"]["hit"],t["hit"])
    return cache["t512"],cache.get("t1024"),counted,digest(fname)


@torch.no_grad()
def run(job,cal=False):
    start()
    if cal:
        seed=SEEDS[job]
        split,offset="cal",0
        scale=read(RECORD/"c-grid/grid_101.json")["result"]["params"]
        files=check_models()
    else:
        cfg=locked()
        seed=SEEDS[job//len(PANELS)]
        split,offset=PANELS[job%len(PANELS)]
        scale=cfg["params"]
        files=read(RECORD/"lock.json")["weights"]
    m=Plate(12 if split in teacher.GEOMETRY else 8)
    t0=now()
    v,r=teacher.observe(m,split,offset,64)
    t=probe(m,v,r,reference=True)
    half=deep=None
    methods=list(PRIMARY)
    recomputed=0
    ref_digest=None
    if seed==101:methods+=list(FIXED)
    if not cal:half,deep,recomputed,ref_digest=refine_once(m,v,r,t,split,offset)
    times=[]; rows=[]
    path=RECORD/f"cal_{seed}.json"
    rates={}
    if not cal:
        assert digest(path)==cfg["cal"][str(seed)]
        rates=read(path)
    prepare=now()-t0
    peak=[float(t["residual"].max())]
    for method in methods:
        a=now()
        pr=estimate(m,v,method,seed,files,scale)
        b=now()
        y=probe(m,v,pr)
        c=now()
        peak.append(float(y["residual"].max()))
        if cal:rates[method]=calibration(t,y)
        prob=torch.tensor(rates[method],device="cuda")[bin_id(y)]
        # Refinement flags are properties of the independent reference, saved once per source.
        extra=method=="norm" and seed==101
        out=outcome(v,t,y,prob,half if extra else None,deep if extra else None)
        if not cal:
            for steps,fine in ((512,half),(1024,deep)):
                out["restricted"+str(steps)]=((timing(y)-timing(fine,steps)).abs().reshape(-1,6).mean(1)
                     if fine is not None else torch.zeros_like(out["life"]))
        assert torch.isfinite(out["life"]).all()
        rows+=flatten(out,method,seed,split,offset)
        times.append(dict(arm=method,n=384,load_encode=b-a,probe=c-b,score=now()-c))
        print(job,seed,split,offset,method,round(float(out["life"].mean()),6),flush=True)
    # All rows must share a schema. Zero placeholders for reference checks use explicit indicators.
    for row in rows:
        row["ref_check"]=int("change512" in row)
        row["deep_check"]=int("change1024" in row)
        for step in ("512","1024"):
            for item in ("change","flips","resolution"):row.setdefault(item+step,0)
    result=save_rows(("cal" if cal else "confirm")+"_"+str(job),rows)
    if cal:result["cal"]=dump(path,rates)
    return dict(**result,work_units=384*len(methods),reference_units=384+recomputed,sensitivity_hash=ref_digest,
                seed=seed,split=split,offset=offset,physics=max(peak),violations=0,timing=times,prepare=prepare,
                nodes=m.n,edges=m.e,wall_s=now()-t0)


def choose(rows):
    table={}
    for arm in ("raw","variation"):
        cells=[r for r in rows if r["arm"]==arm]
        assert len(cells)==(64 if arm in FIXED else 512)
        table[arm]={k:float(np.mean([float(r[k]) for r in cells])) for k in ("life","force")}
    chosen="raw"
    return chosen,table


def freeze():
    files=check_models()
    for phase in ("c-fitdev","c-fit","c-grid","c-cal"):
        assert list(details(RECORD,phase))
    cal={s:digest(RECORD/f"cal_{s}.json") for s in SEEDS}
    control=read(RECORD/"c-grid/grid_101.json")["result"]
    chosen,table=choose(list(records(RECORD,"c-cal")))
    for i,seed in enumerate(SEEDS):
        assert cal[seed]==read(RECORD/f"c-cal/cal_{i}.json")["result"]["cal"]
    settings=dict(chosen=chosen,cal=cal,screen=table,params=control["params"],panels=PANELS,
                  rng=54195662,bootstrap=50000,batch=384,reference=[256,512,1024])
    print("SEAL",chosen,table,lock(files,settings))


if __name__=="__main__":freeze()
