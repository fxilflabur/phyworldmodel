"""Source-paired evaluation. All test sources are distinct from fit, dev and calibration."""
import numpy as np
from analysis_shared import load,details,records,stats,events,grid,crossed,rel

LEARNED=("current","peak","history","accum","command")
RULES=("rule","variation")
REGIMES=("elastic","soft","fatigue","both")


def arr(rows,k,n,paired=True):
    values=[r for r in rows if r["law"] in REGIMES[2:]] if paired else rows
    return grid(values,k,n,2 if paired else 4)


def ratio(rows,x,y):
    num=sum(float(r[x]) for r in rows)
    den=sum(float(r[y]) for r in rows)
    return num/den if den else None


def choose(rows):
    options={}
    for arm in ("current","peak"):
        q=[r for r in rows if r["arm"]==arm]
        assert len(q)==64*4*8
        options[arm]=dict(rank=ratio([r for r in q if r["law"] in REGIMES[2:]],"ordered","comparable"),
                          brier=float(arr(q,"brier",64,False).mean()))
    selected=min(options,key=lambda a:(-options[a]["rank"],options[a]["brier"],a))
    return selected,options


def compare(q,ref,n,seed,local=False):
    num,den=("alt_correct","alt_valid") if local else ("ordered","comparable")
    a,b=arr(q,num,n),arr(ref,num,n)
    w=arr(q,den,n)
    assert np.array_equal(w,arr(ref,den,n))
    if w.sum()==0:return {"eligible_pairs":0}
    z=crossed(a-b,1,seed,w)
    z.update(estimate=float(a.sum()/w.sum()),baseline=float(b.sum()/w.sum()),
             eligible_pairs=int(w[:,0].sum()*2))
    return z


def report(q):
    r=[d for d in q if d["law"] in REGIMES[2:]]
    keys=("brier","hold_alarm","hold_fp","hold_shift","restricted_time","count","slope","force",
          "k_mae","crit_mae","pos","vel","mean_pos","mean_vel","ke")
    return dict(rank=ratio(r,"ordered","comparable"),localized=ratio(r,"alt_correct","alt_valid"),
                **{k:float(np.mean([float(d[k]) for d in q])) for k in keys})


def evaluate(path):
    settings=load(path/"lock.json")["settings"]
    selected=settings["chosen"]
    assert choose(list(records(path,"c-cal")))[0]==selected
    q=list(records(path,"c-confirm"))
    assert len(q)==320*4*(8*5+2)
    uid={(r["split"],r["case"],r["seed"],r["arm"],r["law"]) for r in q}
    assert len(uid)==len(q)
    m={a:[r for r in q if r["arm"]==a and r["split"]=="test"] for a in (*LEARNED,*RULES)}
    controls={a:[r for r in q if r["arm"]==a and r["split"]=="low"] for a in LEARNED}
    assert all(len(controls[a])==64*8*4 for a in LEARNED)
    base=m[selected]
    extras=("brier","slope","force","hold_fp","hold_alarm","hold_shift","restricted_time","count","k_mae","crit_mae")
    out={}
    for name,v in m.items():
        out[name]=report(v)
        if name in LEARNED:
            out[name].update(stats(v,256,4,extras))
            out[name]["low"]=events(controls[name])
            out[name]["low_alarm"]=sum(float(r["hold_alarm"]) for r in controls[name])
        else:
            assert len(v)==256*4 and {r["seed"] for r in v}=={"101"}
    for a in ("peak","current"):
        assert all(r["pred1"]==r["pred6"] for r in m[a])
    assert all(float(r["alt_ties"])==1 for r in m["command"])
    p=compare(m["accum"],base,256,settings["rng"])
    ac=out["accum"]
    bc=out[selected]
    checks=dict(effect=p["delta"]>=.10,interval=p["corrected_lo"]>0,seeds=p["higher_seeds"]>=6,
                hold=ac["hold_fp"]<=bc["hold_fp"] and ac["hold_alarm"]<=bc["hold_alarm"],
                low=ac["low"]["fp"]==0 and ac["low_alarm"]==0,
                position=rel(ac,bc,"pos")<=.02,velocity=rel(ac,bc,"vel")<=.02,f1=ac["f1"]-bc["f1"]>=-.01)
    local=compare(m["accum"],m["command"],256,settings["rng"]+1,True)
    split={name:{law:report([r for r in v if r["law"]==law]) for law in REGIMES} for name,v in m.items()}
    num=[z["numerics"] for z in details(path,"c-confirm") if z["numerics"] and z["split"]=="test"]
    assert len(num)==4
    stability=dict(changed=sum(v["changed_order"] for v in num),pairs=sum(v["pairs"] for v in num),
                   flips=sum(v["flips"] for v in num),total=sum(v["total"] for v in num),
                   mean=float(np.mean([v["mean"] for v in num])),max_batch_p95=max(v["p95"] for v in num))
    independent=[r for r in m["accum"] if r["seed"]=="101" and r["law"] in REGIMES[2:]]
    assert len(independent)==512
    censor={k:int(sum(float(r[k]) for r in independent)) for k in ("censored","tied","comparable")}
    assert sum(censor.values())==512
    return dict(chosen=selected,accepted=all(checks.values()),checks=checks,main=p,local=local,stability=stability,
                censor=censor,scores=out,regimes=split,command=compare(m["accum"],m["command"],256,settings["rng"]+2))
