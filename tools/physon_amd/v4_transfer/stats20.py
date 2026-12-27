"""Frozen confirmatory rules. Paired resampling of independent families and model seeds."""
import numpy as np
from layout20 import GROUPS,METHODS,RNG,span

PRIMARY={
 "A":[("harsh","still_online","still_fixed","ever"),("quiet","kick_online","kick_off","shape")],
 "B":[("wide","field","prior","mse"),("wide","field","prior","pos")],
 "P":[("main",c+"_new",c+"_prev","joint_rate") for c in ("X","XB")],
 "V":[("main","strike_joint","strike_direct","leakage"),("wide","notch_joint","notch_direct","leakage")]}


def metrics(x,names,part,group,model,ref=None):
    col=lambda name:x[...,names.index(name)]
    by_seed=x.mean(0)
    v=dict(zip(names,by_seed.mean(0).tolist()))
    def ratios(a,b):
        return float(np.mean(a/b)) if (b>0).all() else None
    def event(prefix,tp,fp,fn):
        a,b,c=[col(k).mean(0) for k in (tp,fp,fn)]
        v[prefix+"f1"]=ratios(2*a,2*a+b+c)
        v[prefix+"precision"]=ratios(a,a+b)
        v[prefix+"recall"]=ratios(a,a+c)
    event("","tp","fp","fn")
    if part!="P":
        event("future_","ft","ff","fm")
    if part=="A":
        v["delay_detected"]=v["delay_sum"]/v["found"] if v["found"] else None
    if part=="B":
        event("missing_","etp","efp","efn")
        for action in ("strike","side","twist","cycle","notch"):
            event(action+"_",*(action+"_"+k for k in ("tp","fp","fn")))
        v["rmse"]=float(np.sqrt(v["mse"]))
    if part=="P":
        x0=ref[...,names.index("drag255")].mean(1)
        s0=ref[...,names.index("lost255")].mean(1)
        wins=col("drag255").mean(1)<=.95*x0
        safe=col("lost255").mean(1)<=1.05*s0
        v.update(joint_rate=float(np.mean(wins&safe)),over=float(np.mean(~safe)),joint_n=int((wins&safe).sum()),
                 over_n=int((~safe).sum()),closure_max=float(np.abs(col("closure")).max()),
                 kin_closure_max=float(np.abs(col("kin_closure")).max()))
    if part=="V":
        z=x[:,:,-2:].mean(1)
        b=ref[:,:,-2:].mean(1)
        v.update(over=float(np.mean(z>1.05*b)),over_n=int((z>1.05*b).sum()),
                 family_over=float(np.mean(z.mean(1)>1.05*b.mean(1))),
                 timing=v["late_error"]/v["tp"] if v["tp"] else None)
    return dict(part=part,group=group,path=model,n=len(x),**v,p95=float(np.quantile(col("pos").mean(1),.95)))


def resample_matrix(n,draw,step=250):
    rng=np.random.default_rng(draw)
    for _ in range(50000//step):
        yield rng.multinomial(n,np.full(n,1/n),step),rng.multinomial(8,np.full(8,.125),step)


def choose_pairs(part,group):
    selected=[p[1:] for p in PRIMARY[part] if p[0]==group]
    if part=="A":
        more=[(c+"_online",c+"_"+q,k) for c in ("still","kick") for q in ("fixed","coherent","threshold","change","always","off","instant")
              for k in ("ever","by_two","pos","shape","hidden","j_err","vel")]
    if part=="B":
        more=[("field",q,k) for q in ("prior","paired","oracle") for k in
              ("mse","missing_mse","pos","vel","shape","strike_pos","side_pos","twist_pos","cycle_pos","notch_pos","j_err")]
    if part=="P":
        more=[(c+"_new",c+"_"+q,k) for c in ("X","XB") for q in ("prev","LATCH","prior","fixed")
              for k in ("drag255","lost255","leakage","support_cost","old_impulse","new_impulse","pos","kin_abs","healthy_force")]
    if part=="V":
        more=[(c+"_joint",c+"_"+q,k) for c in ("strike","notch") for q in ("direct","initial","native")
             for k in ("leakage","support","initial","earlier","later","pos","kin_abs","j_err","full_integral","full_support")]
    return list(dict.fromkeys(selected+more))


def nonlinear(part,group,method,baseline,names,cases,seeds):
    def score(key):
        d=method[key]
        avg=lambda z:(seeds@z.T)*.125
        if part=="P":
            ref=method[key.split("_")[0]+"_LATCH"]
            force=d[...,names.index("drag255")]-.95*ref[...,names.index("drag255")]
            loss=d[...,names.index("lost255")]-1.05*ref[...,names.index("lost255")]
            return ((avg(force)<=0.)&(avg(loss)<=0.)).astype(float)
        raise ValueError(part)
    return ((score(baseline[0])-score(baseline[1]))*cases).sum(1)/cases.shape[1]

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
        better=1 if key in ("by_two","joint_rate") else -1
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
        checks=dict(reliable=p["wins"]>=6 and (p["lo"]>0 if part=="P" else p["hi"]<0))
        if part=="A":
            if p["group"]=="harsh":
                checks.update(noise=x["ever"]<=.10,stable=x["pos"]<=data["still_off"]["pos"]*1.05,
                    blank=get("missing")["still_online"]["ever"]==get("missing")["kick_online"]["ever"]==0)
            else:
                pressure=get("harsh")
                checks.update(gain=x["shape"]<=.85*y["shape"],position=x["pos"]<=y["pos"],
                         velocity=x["vel"]<=y["vel"],impulse=x["j_err"]<=y["j_err"],
                         detected=pressure["kick_online"]["by_two"]>=.65,
                         robust=pressure["kick_online"]["shape"]<pressure["kick_off"]["shape"])
        if part=="B":
            if p["metric"]=="mse":
                checks.update(field=x["mse"]<=.85*y["mse"],links=x["missing_mse"]<=.90*y["missing_mse"],
                       swap=x["mse"]<data["paired"]["mse"] and x["missing_mse"]<data["paired"]["missing_mse"],
                       blank=all(get("blank")["field"][k]==get("blank")["prior"][k] for k in ("mse","missing_mse","pos")))
            else:
                checks.update(position=x["pos"]<=.85*y["pos"],notch=x["notch_pos"]<y["notch_pos"],
                    reuse=sum(x[k+"_pos"]<y[k+"_pos"] for k in ("side","twist","cycle","notch"))>=3)
        if part=="P":
            b=data[p["left"].split("_")[0]+"_LATCH"]
            checks.update(gain=p["delta"]>=.10,tail=x["over"]<y["over"],force=x["drag255"]<=b["drag255"]*.95,
                   support=x["lost255"]<=1.05*b["lost255"],window=x["leakage"]<b["leakage"],
                   cost=x["support_cost"]<=b["support_cost"]*1.05,position=x["pos"]<=1.02*b["pos"],
                   energy=x["kin_abs"]<=1.05*b["kin_abs"],fracture=x["f1"]>=b["f1"]-.01,
                   negative=get("low")[p["left"]]["all_fp"]==0.)
        if part=="V":
            checks.update(gain=x["leakage"]<=y["leakage"]*.95,support=x["support"]<=y["support"]*1.05,
                   position=x["pos"]<=y["pos"]*1.05,tail=x["over"]<=.25,fracture=x["f1"]>=y["f1"]-.01)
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
