"""Prespecified matched tests. Pure NumPy. FT16 observations remain paired at family level."""
import numpy as np
from plan17 import SECTIONS,RNG,ARMS

PRIMARY={15:(("local","body","shape"),("local","rigid","shape")),
         16:(("field","prior","mse"),("field","prior","missing_mse")),
         17:(("X_kv","X_LATCH","drag255"),("XB_kv","XB_LATCH","drag255"))}
OTHER={
 15:tuple(("local",label,metric) for label in ARMS[15] if label not in ("local","log")
          for metric in ("pos","vel","shape","hidden","centered","strain","j_err","local_velocity","last_shape")
          if ("local",label,metric) not in PRIMARY[15]),
 16:tuple((a,b,k) for a,b in ([("field",label) for label in ARMS[16] if label not in ("field","joint","prior_live")]+
          [("joint","prior_live"),("joint","field"),("prior_live","prior")])
          for k in ("mse","pattern","missing_mse","ap","pos","vel","window","j_err")
          if (a,b,k) not in PRIMARY[16]),
 17:tuple((p+"_kv",p+"_"+b,k) for p in ("X","XB")
          for b in ("LATCH","HR","dense","force","coarse","blind","self","bias","swapped")
          for k in ("drag255","lost255","leakage","old_impulse","new_impulse","support_cost",
                    "kin_abs","pos","vel","healthy_force") if k!="drag255" or b!="LATCH")}


def group_code(stage,g):
    return ("low" if stage==17 else "miss") if g=="control" else g


def mean_stats(stage,g,path,z,cols):
    byseed=z.mean(0)
    d={k:byseed[:,i] for i,k in enumerate(cols)}
    v=dict(zip(cols,byseed.mean(0).tolist()))
    def ratio(name,n,m):
        v[name]=float(np.mean(n/m)) if np.all(m>0) else None
    def event(prefix,t,p,b):
        tp,fp,fn=d[t],d[p],d[b]
        ratio(prefix+"precision",tp,tp+fp)
        ratio(prefix+"recall",tp,tp+fn)
        ratio(prefix+"f1",2*tp,2*tp+fp+fn)
    event("","tp","fp","fn")
    if stage in (15,16):
        event("future_","ft","ff","fm")
    if stage==16:
        event("missing_","etp","efp","efn")
        v["rmse"]=float(np.sqrt(v["mse"]))
        v["contrast_rmse"]=float(np.sqrt(v["pattern"]))
    if stage==17:
        for key in ("closure","kin_closure"):
            v[key+"_max"]=float(np.abs(z[...,cols.index(key)]).max())
    return dict(stage=stage,group=group_code(stage,g),path=path,n=len(z),**v,
                p95=float(np.quantile(z[...,cols.index("pos")].mean(1),.95)))


def contrast(stage,g,streams,cols):
    a,b=SECTIONS[g]
    n=b-a
    pairs=PRIMARY[stage]+OTHER[stage]
    assert len(pairs)==len(set(pairs))
    rows=[]
    matrix=[]
    for left,right,k in pairs:
        j=cols.index(k)
        x,y=[streams[t][a:b,:,j] for t in (left,right)]
        gap=x-y
        matrix.append(gap)
        improve=gap if k!="ap" else -gap
        rows.append(dict(stage=stage,group=g,left=left,right=right,metric=k,primary=g=="main" and (left,right,k) in PRIMARY[stage],
                  estimate=float(x.mean()),control=float(y.mean()),delta=float(gap.mean()),
                  change=float(gap.mean()/y.mean()) if y.mean() else None,
                  wins=int((improve.mean(0)<0).sum()),better=int((improve.mean(1)<0).sum())))
    d=np.stack(matrix,-1).reshape(n*8,-1)
    rng=np.random.default_rng(RNG[stage]+int(g=="stress"))
    sims=[]
    for _ in range(100):
        scene=rng.multinomial(n,np.full(n,1/n),500)
        seed=rng.multinomial(8,np.full(8,1/8),500)
        # Separable paired resampling from the original 2-D array.
        sample=(scene@d.reshape(n,-1)).reshape(500,8,-1)/n
        sims.append((sample*seed[:,:,None]).sum(1)/8.)
    low,high=np.quantile(np.vstack(sims),[.0125,.9875],axis=0)
    for i,row in enumerate(rows):
        row.update(lo=float(low[i]),hi=float(high[i]))
    return rows


def decide(stage,metrics,pairs):
    outcomes=[]
    main={q["path"]:q for q in metrics if q["group"]=="main"}
    neg={q["path"]:q for q in metrics if q["group"] in ("miss","low")}
    for p in pairs:
        if not p["primary"]:
            continue
        l,b=p["left"],p["right"]
        x=main[l]
        y=main[b]
        checks=dict(interval=p["hi"]<0 and p["wins"]>=6)
        if stage==15:
            base=main["body"]
            checks.update(gain=p["change"]<=(-.10 if b=="body" else -.05),pos=x["pos"]<=base["pos"]*1.05,
                        vel=x["vel"]<=base["vel"]*1.05,impulse=x["j_err"]<=base["j_err"]*1.10,
                        f1=x["f1"]>=base["f1"]-.02,negative=neg[l]["hit"]==neg[l]["impulse"]==0.)
        if stage==16:
            checks.update(gain=p["change"]<=(-.15 if p["metric"]=="mse" else -.05),pattern=x["pattern"]<y["pattern"],
                       swap_material=x["mse"]<main["paired"]["mse"],swap_link=x["missing_mse"]<main["paired"]["missing_mse"],
                       impact=x["pos"]<y["pos"],uninformative=all(neg[l][k]==neg[b][k] for k in ("mse","missing_mse","pos")))
        if stage==17:
            hr=main[l.split("_")[0]+"_HR"]
            checks.update(gain=p["change"]<=-.05,hr=x["drag255"]<=hr["drag255"],support=x["lost255"]<=y["lost255"]*1.05,
                         force_window=x["leakage"]<y["leakage"],support_window=x["support_cost"]<=y["support_cost"]*1.05,
                         pos=x["pos"]<=y["pos"]*1.02,energy=x["kin_abs"]<=y["kin_abs"]*1.05,
                         f1=x["f1"]>=y["f1"]-.01,negative=neg[l]["all_fp"]==0.)
        outcomes.append(dict(stage=stage,left=l,right=b,metric=p["metric"],estimate=p["estimate"],control=p["control"],
              change=p["change"],lo=p["lo"],hi=p["hi"],wins=p["wins"],better=p["better"],
              passed=all(checks.values()),failed="|".join(k for k,v in checks.items() if not v)))
    assert len(outcomes)==2
    return outcomes
