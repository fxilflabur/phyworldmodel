"""FT7D frozen intersection gate, paired over distinct scenes and model seeds."""
import numpy as np
from statistics7 import COLS,INDEX,PACK,P_INDEX,CONDITIONS,event_metrics,packet_metrics,average
NAMES=("main","low","stress")
SIZES=(512,64,128)
SPLITS={"main":(0,512),"low":(512,576),"stress":(576,704)}
METHODS=("K","N","R","IR","H","GR","HR","LAST")
LABELS=("OPEN",)+tuple(c+"_"+k for c in CONDITIONS for k in METHODS)
COMPARISONS=("K","N","IR","GR","R","H","LAST","OPEN")
RNG=2026127450


def contrasts(raw,group):
    start,end=SPLITS[group]
    n=end-start
    results=[]
    temp=[]
    for mode in CONDITIONS:
        for ref in COMPARISONS:
            key=mode+"_"+ref if ref!="OPEN" else ref
            x=raw[mode+"_HR"][start:end]
            y=raw[key][start:end]
            z=x[:,:,0]-y[:,:,0]
            temp.append(z)
            extra={k:float(x[:,:,INDEX[k]].mean()/y[:,:,INDEX[k]].mean()-1.) for k in ("vel","window","kin_abs")}
            results.append(dict(group=group,mode=mode,ref=ref,mean=float(x[:,:,0].mean()),base=float(y[:,:,0].mean()),
                           delta=float(z.mean()),relative=float(z.mean()/y[:,:,0].mean()),better=int((z.mean(1)<0).sum()),
                           wins=int((z.mean(0)<0).sum()),**extra))
    d=np.stack(temp,-1).reshape(n,-1)
    g=np.random.default_rng(RNG+int(group=="stress"))
    draws=[]
    for _ in range(100):
        i=g.integers(0,n,(500,n))
        j=g.integers(0,8,(500,8))
        counts=np.bincount((i+n*np.arange(500)[:,None]).ravel(),minlength=n*500).reshape(500,n)
        values=(counts.astype(np.float64)@d).reshape(500,8,-1)/n
        draws.append(np.take_along_axis(values,j[:,:,None],axis=1).mean(1))
    q=np.quantile(np.concatenate(draws),[.025,.975,.0125,.9875,.025/6,1-.025/6],axis=0)
    for j,row in enumerate(results):
        row.update(lo=float(q[0,j]),hi=float(q[1,j]),lo975=float(q[2,j]),hi975=float(q[3,j]),
                   lo6=float(q[4,j]),hi6=float(q[5,j]))
    return results


def verdict(paired,metrics,perf):
    values={(v["group"],v["tag"]):v for v in metrics}
    out=[]
    for row in paired:
        ref=row["ref"]
        if row["group"]!="main" or ref not in ("K","N","IR","GR"):
            continue
        mode=row["mode"]
        left=mode+"_HR"
        gain=values["main",left]["f1"]-values["main",mode+"_"+ref]["f1"]
        fp=values["low",left]["all_fp"]
        part="975" if ref=="GR" else "6"
        position=row["hi"+part]<0 and row["wins"]>=6
        passed=position and row["vel"]<=.02 and gain>=-.01 and fp==0
        out.append(dict(mode=mode,ref=ref,ci=97.5 if ref=="GR" else 100-5/6,delta=row["delta"],
                        relative=row["relative"],lo=row["lo"+part],hi=row["hi"+part],velocity=row["vel"],
                        wins=row["wins"],better=row["better"],f1=gain,fp=fp,position=position,passed=passed))
    final=[]
    for m in CONDITIONS:
        gates={q["ref"]:q["passed"] for q in out if q["mode"]==m}
        performance=next(r for r in perf if r["tag"]==m+"_HR")
        cost=max(float(performance["time_ratio"]),float(performance["memory_ratio"]))<=2.
        main=all(gates[k] for k in ("K","N","IR"))
        final.append(dict(mode=m,quality=main,cost=cost,memory=gates["GR"],approved=main and cost))
    return out,final
