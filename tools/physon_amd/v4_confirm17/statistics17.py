"""Frozen paired analysis of the disjoint follow-up. No model or teacher imports."""
import numpy as np
from design17 import ARMS,LIMITS,RNG
from paired17 import mean_stats,decide as initial17

PRIMARY={
 15:(("flex_trust","flex_off","shape"),("quiet_trust","quiet_raw","pos")),
 16:(("aug","field","mse"),("aug","field","missing_mse")),
 17:(("X_kv","X_LATCH","drag255"),("XB_kv","XB_LATCH","drag255"))}
FOCUS={15:"main",16:"stress",17:"main"}
DIAG={
 15:[(c+"_"+a,c+"_"+b,m) for c in ("flex","quiet")
      for a,b in (("trust","off"),("trust","raw"),("trust","rms"),("trust","always"),("trust","known"),
                  ("aug_trust","aug_off"),("aug_trust","trust"))
      for m in ("pos","shape","vel","j_err","hidden","strain")],
 16:[("aug",b,m) for b in ("field","prior","paired")
      for m in ("mse","missing_mse","pos","vel","pattern","j_err")],
 17:[(c+"_kv",c+"_"+b,m) for c in ("X","XB") for b in ("HR","LATCH","coarse")
      for m in ("drag255","lost255","leakage","support_cost","old_impulse","new_impulse","pos","kin_abs",
                "healthy_force")]}


def splits(stage):
    a,b,c,d=LIMITS[stage]
    return {"main":(a,b),"control":(b,c),"stress":(c,d)}


def contrast(stage,g,streams,cols):
    a,b=splits(stage)[g]
    n=b-a
    pairs=list(PRIMARY[stage])+[x for x in DIAG[stage] if x not in PRIMARY[stage]]
    assert len(set(pairs))==len(pairs)
    rows=[]
    mat=[]
    for left,right,k in pairs:
        x,y=[streams[key][a:b,:,cols.index(k)] for key in (left,right)]
        delta=x-y
        # Supplemental margin against the +5% support ceiling, distinct from gain tests.
        margin=stage==17 and k in ("lost255","support_cost") and right.endswith("_LATCH")
        mat.append(delta)
        if margin:
            mat.append(x-1.05*y)
        rows.append(dict(stage=stage,group=g,left=left,right=right,metric=k,
                         primary=g==FOCUS[stage] and (left,right,k) in PRIMARY[stage],
                         estimate=float(x.mean()),control=float(y.mean()),delta=float(delta.mean()),
                         change=float(delta.mean()/y.mean()) if y.mean() else None,
                         wins=int((delta.mean(0)<0).sum()),better=int((delta.mean(1)<0).sum()),
                         margin=float((x-1.05*y).mean()) if margin else None))
    d=np.stack(mat,-1).reshape(n*8,-1)
    rng=np.random.default_rng(RNG[stage]+int(g=="stress"))
    sims=[]
    for _ in range(100):
        scene=rng.multinomial(n,np.full(n,1/n),500)
        seed=rng.multinomial(8,np.full(8,1/8),500)
        means=(scene@d.reshape(n,-1)).reshape(500,8,-1)/n
        sims.append((means*seed[:,:,None]).sum(1)/8.)
    lo,hi=np.quantile(np.vstack(sims),[.0125,.9875],axis=0)
    i=0
    for row in rows:
        row.update(lo=float(lo[i]),hi=float(hi[i]),margin_lo=None,margin_hi=None)
        i+=1
        if row["margin"] is not None:
            row.update(margin_lo=float(lo[i]),margin_hi=float(hi[i]))
            i+=1
    assert i==len(mat)
    return rows


def decide(stage,metrics,pairs):
    if stage==17:
        return initial17(stage,metrics,pairs)
    group=lambda g:{q["path"]:q for q in metrics if q["group"]==g}
    main,pressure,negative=map(group,("main","stress","miss"))
    outcomes=[]
    for p in pairs:
        if not p["primary"]:
            continue
        l,b,k=p["left"],p["right"],p["metric"]
        checks=dict(interval=p["hi"]<0 and p["wins"]>=6,gain=p["change"]<=-.15)
        if stage==15:
            if l=="flex_trust":
                checks.update(pos=main[l]["pos"]<=main[b]["pos"],vel=main[l]["vel"]<=main[b]["vel"])
            else:
                checks.update(clean=main[l]["pos"]<=main["quiet_off"]["pos"]*1.05)
        else:
            checks.update(prior=pressure[l][k]<pressure["prior"][k],impact=pressure[l]["pos"]<pressure[b]["pos"],
                         fallback=negative[l][k]==negative["prior"][k])
        outcomes.append(dict(stage=stage,left=l,right=b,metric=k,estimate=p["estimate"],control=p["control"],
           change=p["change"],lo=p["lo"],hi=p["hi"],wins=p["wins"],better=p["better"],
           passed=bool(all(checks.values())),failed="|".join(k for k,v in checks.items() if not v)))
    assert len(outcomes)==2
    return outcomes


def replacement(rows):
    main={q["path"]:q for q in rows if q["stage"]==16 and q["group"]=="main"}
    changes={k:main["aug"][k]/main["field"][k]-1 for k in ("mse","missing_mse")}
    return dict(relative=changes,allowed=all(x<=.20 for x in changes.values()))
