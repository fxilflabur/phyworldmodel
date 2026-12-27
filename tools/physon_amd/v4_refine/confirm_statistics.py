"""Independent confirmation gates for the four proposed controls."""
import numpy as np
from rules14 import RNG as RANDOM,EFFECTS as PRIMARY,FURTHER as SECONDARY,ARMS
from statistics14 import summary,SECTIONS

def ratio(a,b):
    return float(a/b) if b!=0 else None


def estimate(stage,group,data,names,draws=50000):
    a,b=SECTIONS[group]
    n=b-a
    keys=PRIMARY[stage]+SECONDARY[stage]
    assert len(keys)==len(set(keys))
    contrasts=[]
    diffs=[]
    for left,right,k in keys:
        ix=names.index(k)
        x,y=(data[p][a:b,:,ix] for p in (left,right))
        gap=x-y
        diffs.append(gap)
        contrasts.append(dict(stage=stage,group=group,left=left,right=right,metric=k,
                primary=(left,right,k) in PRIMARY[stage] and group==("stress" if stage==14 and left=="blend" else "main"),estimate=float(x.mean()),
                control=float(y.mean()),delta=float(gap.mean()),change=ratio(gap.mean(),y.mean()),
                wins=int((gap.mean(0)<0).sum()),better=int((gap.mean(1)<0).sum())))
    # Scene and seed are independently sampled with replacement. Each draw is paired across methods.
    rng=np.random.default_rng(RANDOM[stage]+int(group=="stress"))
    matrix=np.stack(diffs,-1).reshape(n*8,-1)
    samples=[]
    for _ in range(draws//500):
        scene=rng.multinomial(n,np.full(n,1./n),size=500)
        seed=rng.multinomial(8,np.full(8,.125),size=500)
        w=(scene[:,:,None]*seed[:,None]).reshape(500,n*8)
        samples.append((w.astype(float)@matrix)/(8.*n))
    q=np.quantile(np.concatenate(samples),(.025,.975,.0125,.9875,.00625,.99375),axis=0)
    for j,v in enumerate(contrasts):
        v.update(dict(zip(("lo95","hi95","lo975","hi975","lo9875","hi9875"),q[:,j].tolist())))
    return contrasts



def gates(stage,rows,contrasts):
    values={(r["path"],r["group"]):r for r in rows}
    decisions=[]
    for pair in contrasts:
        if not pair["primary"]:
            continue
        a,b,k,g=[pair[x] for x in ("left","right","metric","group")]
        x=values[a,g]
        y=values[b,g]
        controls=values[a,"miss" if stage>=13 else "low"]
        def rel(key):
            return x[key]/y[key]-1.
        checks={"interval":pair["hi975"]<0 and pair["wins"]>=6}
        if stage==11:
            hr=values[a.split("_")[0]+"_HR",g]
            checks.update(force=rel("drag255")<=-.05,hr=x["drag255"]<=hr["drag255"],
                    support=rel("lost255")<=.05,pos=rel("pos")<=.02,kinetic=rel("kin_abs")<=.05,
                    f1=x["f1"]>=y["f1"]-.01,low=controls["all_fp"]==0)
        if stage==12:
            if b=="clear":
                checks=dict(noninferior=pair["hi975"]<=.05*y["pos"],velocity=rel("vel")<=.05,
                            f1=x["f1"]>=y["f1"]-.01,low=controls["all_fp"]==0.)
            else:
                checks.update(benefit=rel("pos")<=-.05)
        if stage==13:
            checks.update(benefit=rel("j_err")<=-.15,pos=rel("pos")<=.03,velocity=rel("vel")<=.03,
                          f1=x["f1"]>=y["f1"]-.01,miss=controls["impulse"]==controls["hit"]==0.)
        if stage==14:
            checks.update(accuracy=x["joint"]>=y["joint"]-.01,pos=rel("pos")<=.03,
                          clean=values[a,"main"]["joint"]>=values[b,"main"]["joint"]-.01,
                          neutral=controls["surprise"]<.001)
        decisions.append(dict(stage=stage,group=g,left=a,right=b,metric=k,change=pair["change"],lo=pair["lo975"],hi=pair["hi975"],
                       wins=pair["wins"],better=pair["better"],pos=rel("pos"),vel=rel("vel"),f1=x["f1"]-y["f1"],
                       passed=all(checks.values()),failed="|".join(k for k,v in checks.items() if not v)))
    assert len(decisions)==len(PRIMARY[stage])
    return decisions
