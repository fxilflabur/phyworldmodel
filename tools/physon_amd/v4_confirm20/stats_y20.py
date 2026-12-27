"""Frozen second panel. Each column is defined independently of the previous test outcomes."""
import numpy as np
from stats20 import nonlinear,resample_matrix,metrics
from design_y20 import GROUPS,span,RNG,METHODS

PRIMARY={
    "A":[("late","kick_terminal","kick_online","found"),("late","kick_terminal","kick_online","shape")],
    "B":[("joint","joint","original","mse"),("joint","joint","original","pos")],
    "P":[("main",k+"_protected",k+"_prev","joint_rate") for k in ("X","XB")],
}


def choose_pairs(part,group):
    primary=[t[1:] for t in PRIMARY[part] if t[0]==group]
    if part=="A":
        pairs=[(k+"_terminal",k+"_"+method,metric) for k in ("still","kick") for method in ("online","off")
            for metric in ("ever","found","by_two","pos","vel","shape","hidden","j_err")]
    elif part=="B":
        pairs=[("joint",method,metric) for method in ("original","prior","links","material")
             for metric in ("mse","missing_mse","shape","pos","strike_pos","side_pos","cycle_pos","notch_pos",
                            "twist_pos","vel","j_err")]
    else:
        pairs=[(k+"_protected",k+"_"+method,metric) for k in ("X","XB") for method in ("LATCH","prev","first")
             for metric in ("drag255","lost255","leakage","old_impulse","new_impulse","support_cost","pos","kin_abs")]
        if group=="main":
            pairs+=[(k+"_protected",k+"_first","joint_rate") for k in ("X","XB")]
    return list(dict.fromkeys(primary+pairs))


def contrasts(part,group,values,names):
    a,b=span(part,group)
    data={k:v[a:b] for k,v in values.items()}
    n=b-a
    identifiers=choose_pairs(part,group)
    differences=[]
    rows=[]
    nonlinear_ids=[]
    for l,r,key in identifiers:
        special=key=="joint_rate"
        if special:
            base=data[l.split("_")[0]+"_LATCH"]
            def rate(t):
                x=data[t]
                u=x[...,names.index("drag255")]-.95*base[...,names.index("drag255")]
                z=x[...,names.index("lost255")]-1.05*base[...,names.index("lost255")]
                return ((u.mean(1)<=0.)&(z.mean(1)<=0.)).astype(float),((u<=0.)&(z<=0.)).mean(0)
            x,p=rate(l)
            y,q=rate(r)
            seed=p-q
            local=x-y
            differences.append(np.zeros((n,8)))
            nonlinear_ids.append((len(rows),(l,r)))
        else:
            x,y=[data[s][...,names.index(key)] for s in (l,r)]
            delta=x-y
            seed,local=delta.mean(0),delta.mean(1)
            differences.append(delta)
        better=1 if key in ("by_two","found","joint_rate") else -1
        diff=float(x.mean()-y.mean())
        rows.append(dict(part=part,group=group,left=l,right=r,metric=key,
                   primary=(group,l,r,key) in PRIMARY[part],
                   estimate=float(x.mean()),control=float(y.mean()),delta=diff,
                   relative=float(diff/y.mean()) if y.mean()!=0 else None,
                   wins=int((seed*better>0).sum()),improved=int((local*better>0).sum())))
    matrix=np.stack(differences,-1).reshape(n,-1)
    results=[]
    for cases,seeds in resample_matrix(n,RNG[part]+100*list(GROUPS[part]).index(group)):
        samples=(((cases@matrix).reshape(len(cases),8,-1)/n)*seeds[:,:,None]).sum(1)/8.
        for j,key in nonlinear_ids:
            samples[:,j]=nonlinear(part,group,data,key,names,cases,seeds)
        results.append(samples)
    lo,hi=np.quantile(np.vstack(results),[.0125,.9875],axis=0)
    for i,q in enumerate(rows):
        q.update(lo=float(lo[i]),hi=float(hi[i]))
    return rows


def judgement(part,rows,tests):
    get=lambda g:{z["path"]:z for z in rows if z["group"]==g}
    result=[]
    for p in tests:
        if not p["primary"]:
            continue
        data=get(p["group"])
        x,y=data[p["left"]],data[p["right"]]
        positive=p["metric"] in ("found","joint_rate")
        checks=dict(reliable=p["wins"]>=6 and (p["lo"]>0 if positive else p["hi"]<0))
        if part=="A":
            checks["gain"]=p["delta"]>=.10 if positive else x["shape"]<=y["shape"]*.95
            for g in ("quiet","late","harsh"):
                z=get(g)
                checks[g+"_false"]=z["still_terminal"]["ever"]<=(.10 if g=="harsh" else .05)
                checks[g+"_quiet"]=z["still_terminal"]["pos"]<=z["still_off"]["pos"]*1.05
                if g!="late":
                    checks[g+"_shape"]=z["kick_terminal"]["shape"]<=z["kick_online"]["shape"]*1.05
            checks["blank"]=get("missing")["still_terminal"]["ever"]==get("missing")["kick_terminal"]["ever"]==0.
        if part=="B":
            checks["gain"]=x[p["metric"]]<=y[p["metric"]]*(.85 if p["metric"]=="mse" else .95)
            checks.update(prior=x["mse"]<data["prior"]["mse"],link=x["missing_mse"]<=y["missing_mse"],
                     fallback=all(get("blank")["joint"][k]==get("blank")["prior"][k] for k in ("mse","missing_mse","pos")))
        if part=="P":
            b=data[p["left"].split("_")[0]+"_LATCH"]
            checks.update(gain=p["delta"]>=.10,tail=x["over"]<y["over"],force=x["drag255"]<=b["drag255"]*.95,
                   support=x["lost255"]<=1.05*b["lost255"],window=x["leakage"]<b["leakage"],
                   cost=x["support_cost"]<=b["support_cost"]*1.05,position=x["pos"]<=1.02*b["pos"],
                   energy=x["kin_abs"]<=1.05*b["kin_abs"],fracture=x["f1"]>=b["f1"]-.01,
                   negative=get("low")[p["left"]]["all_fp"]==0.)
        result.append(dict(**p,passed=bool(all(checks.values())),failed="|".join(k for k,v in checks.items() if not v)))
    assert len(result)==2
    return result


def summarize(part,streams,names):
    scores=[]
    seeds=[]
    comparisons=[]
    for group in GROUPS[part]:
        a,b=span(part,group)
        for k in METHODS[part]:
            ref=None
            if part=="P":
                ref=streams[k.split("_")[0]+"_LATCH"][a:b]
            if part=="V":
                ref=streams[k.split("_")[0]+"_direct"][a:b]
            scores.append(metrics(streams[k][a:b],names,part,group,k,ref))
            for i in range(8):
                s=streams[k][a:b,i:i+1]
                base=None if ref is None else ref[:,i:i+1]
                seeds.append(dict(seed=101+i,**metrics(s,names,part,group,k,base)))
        if group not in ("missing","blank","low"):
            comparisons+=contrasts(part,group,streams,names)
    return scores,seeds,comparisons,judgement(part,scores,comparisons)


def general(scores):
    relative={}
    for g in ("main","wide"):
        z={v["path"]:v for v in scores if v["group"]==g}
        relative[g]={k:float(z["joint"][k]/z["original"][k]-1.) for k in ("mse","missing_mse","pos")}
    return dict(relative=relative,can_replace=all(v<=.10 for row in relative.values() for v in row.values()))
