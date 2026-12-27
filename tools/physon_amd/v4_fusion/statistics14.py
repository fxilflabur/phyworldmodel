"""Frozen endpoint logic. Pure NumPy, works without models or aggregate receipts."""
import numpy as np
from plan14 import ARMS,RANDOM,SEEDS

SECTIONS={"main":(0,256),"low":(256,320),"stress":(320,448)}
PRIMARY={11:tuple((c+"_"+k,c+"_LATCH","drag255") for k in ("dense","selective") for c in ("X","XB")),
         12:(("V_gate","V_jpeg","pos"),("VD_gate","VD_jpeg","pos")),
         13:(("multi","open","pos"),("multi","single","pos")),
         14:(("learned","prior","material"),("learned","prior","link"))}
SECONDARY={11:tuple((c+"_"+a,c+"_"+b,k) for c in ("X","XB") for a,b in
                  (("dense","current"),("dense","HR"),("selective","HR"),("dense","rule"),("selective","LATCH"))
                  for k in ("pos","drag255","lost255","kin_abs","earlier","later") if (a,b,k)!=("selective","LATCH","drag255")),
           12:tuple((c+"_"+a,c+"_"+b,k) for c in ("V","VD") for a,b in
                    (("gate","clear"),("gate","gauss"),("gate","net"),("net","gauss"),("restored","clear"),("gauss","jpeg"))
                   for k in ("pos","vel","early_survivor")),
           13:tuple(("multi",b,k) for b in ("open","single","second","third","early","fixed","memoryless","rgb","ideal")
                  for k in ("pos","vel","onset","j_err","window") if not (b in ("open","single") and k=="pos")),
           14:tuple((a,b,k) for a,b in (("learned","prior"),("learned","explicit"),("learned","oracle"),
                    ("joint","biased"),("joint","joint_explicit"),("joint","joint_oracle"),("joint","learned"),
                    ("learned","at44"),("learned","at68")) for k in ("pos","material","link","nll")
                    if not (a=="learned" and b=="prior" and k in ("material","link")))}


def ratio(a,b):
    return float(a/b) if b!=0 else None


def summary(stage,group,path,values,names):
    # Counterfactual rows have already been averaged within each family, never pooled as independent.
    v=values.mean(0)
    z={k:v[:,j] for j,k in enumerate(names)}
    metrics=dict(zip(names,v.mean(0).tolist()))
    def f1(prefix,t,p,n):
        tp,fp,fn=z[t],z[p],z[n]
        for k,a,b in (("precision",tp,tp+fp),("recall",tp,tp+fn),("f1",2*tp,2*tp+fp+fn)):
            metrics[prefix+k]=float((a/b).mean()) if np.all(b>0.) else None
    f1("","tp","fp","fn")
    if stage>=13:
        f1("future_","ft","ff","fm")
        metrics["max_overlap"]=float(values[...,names.index("overlap")].max())
    if stage==11:
        for k in ("closure","kin_closure"):
            metrics[k+"_max"]=float(np.max(np.abs(values[...,names.index(k)])))
    if stage==12:
        for k,n,d in (("coverage","accepted",None),("pixel_error","error_sum","correct"),
                      ("accept_precision","correct","accepted"),("accept_recall","correct","eligible"),
                      ("gain","gain_sum","count")):
            metrics[k]=ratio(metrics[n],metrics[d] if d else 6400.)
    return dict(stage=stage,group=("miss" if group=="low" and stage>=13 else group),path=path,n=len(values),
                **metrics,p95=float(np.quantile(values[...,names.index("pos")].mean(1),.95)))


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
                primary=group=="main" and (left,right,k) in PRIMARY[stage],estimate=float(x.mean()),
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


def gates(stage,rows,pairs):
    out=[]
    primary={v["path"]:v for v in rows if v["group"]=="main"}
    negative={v["path"]:v for v in rows if v["group"] in ("low","miss")}
    for r in pairs:
        if not r["primary"]:
            continue
        left,right=r["left"],r["right"]
        x,y=primary[left],primary[right]
        def rel(k):
            return x[k]/y[k]-1.
        bound=r["hi9875"] if stage==11 else r["hi975"]
        reliable=r["wins"]>=6 and bound<0
        checks=dict(reliable=reliable)
        if stage==11:
            hr=primary[left.split("_")[0]+"_HR"]
            checks.update(force=rel("drag255")<=-.05,hr=x["drag255"]<=hr["drag255"],support=rel("lost255")<=.05,
                    position=rel("pos")<=.02,kinetic=rel("kin_abs")<=.05,f1=x["f1"]>=y["f1"]-.01,
                    low=negative[left]["all_fp"]==0)
        if stage==12:
            clean=left.split("_")[0]+"_clear"
            base=primary[clean]
            noninferior=next(k for k in pairs if k["group"]=="main" and k["left"]==left and k["right"]==clean and k["metric"]=="pos")
            checks.update(recovery=rel("pos")<=-.05,low=negative[left]["all_fp"]==0)
            extra=dict(pos=noninferior["hi975"]<=.05*base["pos"],velocity=x["vel"]<=1.05*base["vel"],
                       f1=x["f1"]>=base["f1"]-.01,low=checks["low"])
        if stage==13:
            single=primary["single"]
            checks.update(precision=rel("pos")<=(-.20 if right=="open" else -.05),
                         velocity=x["vel"]<=1.05*single["vel"],f1=x["f1"]>=single["f1"]-.02,
                         miss=negative[left]["impulse"]==negative[left]["hit"]==0.)
        if stage==14:
            checks.update(brier=r["change"]<=-.1,acc=x[r["metric"]+"_acc"]>=.65,pos=x["pos"]<y["pos"],
                          neutral=negative[left]["surprise"]<.001)
        def rejected(items):
            return "|".join(k for k,v in items.items() if not v)
        out.append(dict(stage=stage,left=left,right=right,metric=r["metric"],change=r["change"],
                       wins=r["wins"],better=r["better"],lo=r["lo9875"] if stage==11 else r["lo975"],hi=bound,
                       hi_original=r["hi975"],position=rel("pos"),velocity=rel("vel"),f1=x["f1"]-y["f1"],
                       passed=all(checks.values()),failed=rejected(checks),clean=all(extra.values()) if stage==12 else None,
                       clean_fail=rejected(extra) if stage==12 else ""))
    assert len(out)==len(PRIMARY[stage])
    return out
