"""Statistical rules for the separate FT8R and FT9R panel. CPU only."""
import numpy as np
from analyse import GROUPS,metrics

CONFIDENCE=tuple(c+"_"+k for c in ("X","XB") for k in ("HR","ENERGY","SHARP","LATCH"))
CAMERA=("V","VD","JV","JVD","VDR")
PAIRS=tuple((c+"_"+a,c+"_"+b) for c in ("X","XB") for a,b in
            (("LATCH","HR"),("LATCH","ENERGY"),("LATCH","SHARP"),("ENERGY","HR")))+(
            ("JV","V"),("JVD","VD"),("VDR","VD"),("JVD","JV"))


def paired(data,names,group):
    start,end=GROUPS[group]
    n=end-start
    rows=[]
    changes=[]
    for l,r in PAIRS:
        visual=l in CAMERA
        stage="FT9" if visual else "FT8"
        stats=("pos","vel","kin_abs","early_survivor") if visual else (
                "kin_abs","pos","vel","early_survivor","lost48","leak48","drag48")
        for col in stats:
            i=names[stage].index(col)
            x,y=[data[stage][k][start:end,:,i] for k in (l,r)]
            shift=x-y
            changes.append(shift)
            rows.append(dict(group=group,left=l,right=r,col=col,mean=float(x.mean()),baseline=float(y.mean()),
                         delta=float(shift.mean()),relative=float(shift.mean()/y.mean()) if y.mean() else None,
                         wins=int((shift.mean(0)<0).sum()),better=int((shift.mean(1)<0).sum())))
    flat=np.stack(changes,2).reshape(n,-1)
    rng=np.random.default_rng(2026128250+int(group=="stress"))
    draw=[]
    for rep in range(100):
        i=rng.integers(0,n,(500,n))
        s=rng.integers(0,8,(500,8))
        freq=np.bincount((i+np.arange(500)[:,None]*n).ravel(),minlength=500*n).reshape(500,n)
        z=(freq.astype(float)@flat).reshape(500,8,-1)/n
        draw.append(np.take_along_axis(z,s[:,:,None],1).mean(1))
    q=np.quantile(np.concatenate(draw),[.025,.975,.0125,.9875],axis=0)
    for j,k in enumerate(rows):
        for key,v in zip(("lo","hi","lo975","hi975"),q[:,j]):
            k[key]=float(v)
    return rows


def verdict(averages,pairs):
    lookup={(r["path"],r["group"]):r for r in averages}
    out=[]
    for l,r in (("X_LATCH","X_HR"),("XB_LATCH","XB_HR"),("JV","V"),("JVD","VD")):
        cam=l in CAMERA
        key="pos" if cam else "kin_abs"
        c=next(v for v in pairs if v["group"]=="main" and v["left"]==l and v["right"]==r and v["col"]==key)
        a,b=lookup[l,"main"],lookup[r,"main"]
        v=a["vel"]/b["vel"]-1
        x=a["pos"]/b["pos"]-1
        df=a["f1"]-b["f1"]
        low=lookup[l,"low"]["all_fp"]
        early=a["early_survivor"]/b["early_survivor"]-1
        support=precision=force=correction=None
        if cam:
            passed=c["hi975"]<.05*b["pos"] and v<=.05 and df>=-.01 and not low
        else:
            support=a["lost48"]/b["lost48"]-1
            precision=a["correct_fraction"]
            energy=lookup[l.split("_")[0]+"_ENERGY","main"]
            force=a["drag48"]/energy["drag48"]-1
            correction=precision is not None and precision>=.60 and force<=.10
            passed=(c["hi975"]<0 and c["wins"]>=6 and early<=-.2 and support<0 and x<=.02
                    and v<=.02 and df>=-.01 and not low)
        out.append(dict(left=l,right=r,col=key,change=c["relative"],low=c["lo975"],high=c["hi975"],
                        wins=c["wins"],position=x,velocity=v,f1=df,early=early,negative=low,support=support,
                        precision=precision,force=force,correction=correction,passed=bool(passed)))
    return out
