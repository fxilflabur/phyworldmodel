"""Independent FT7B paired inference. No accelerator packages needed."""
import numpy as np
from statistics7 import INDEX,event_metrics,average,packet_metrics,PACK,P_INDEX,COLS,PARENTS,CONDITIONS

METHODS=("K","N","M","R","C","Q","I","Z")
LABELS=tuple(c+"_"+k for c in CONDITIONS for k in METHODS)
SPLITS={"main":(0,256),"low":(256,320)}
COMPARISONS=(("R","M"),("R","K"),("R","N"),("R","I"),("R","Z"),("R","C"),("R","Q"),
             ("C","N"),("Q","N"),("M","K"),("M","N"),("N","K"))
SAMPLES=50000
STATE=2026127250


def pairs(raw):
    ledgers=[]
    endpoints=[]
    for p in PARENTS:
        for c in CONDITIONS:
            for k,m in COMPARISONS:
                left=raw[p][c+"_"+k][:256]
                right=raw[p][c+"_"+m][:256]
                x=left[:,:,0]
                y=right[:,:,0]
                z=x-y
                endpoints.append(z)
                shift={col:float(left[:,:,INDEX[col]].mean()/right[:,:,INDEX[col]].mean()-1)
                       for col in ("vel","window","kin_abs")}
                ledgers.append(dict(prior=p,mode=c,left=k,right=m,estimate=float(x.mean()),base=float(y.mean()),
                           delta=float(z.mean()),relative=float(z.mean()/y.mean()),wins=int((z.mean(0)<0).sum()),
                           better=int((z.mean(1)<0).sum()),**shift))
    data=np.stack(endpoints,-1).reshape(256,-1)
    rng=np.random.default_rng(STATE)
    reps=[]
    for i in range(100):
        ids=rng.integers(0,256,(500,256))
        seeds=rng.integers(0,8,(500,8))
        freq=np.bincount((ids+256*np.arange(500)[:,None]).ravel(),minlength=128000).reshape(500,256)
        v=(freq.astype(np.float64)@data).reshape(500,8,-1)/256.
        reps.append(np.take_along_axis(v,seeds[:,:,None],axis=1).mean(1))
    limits=np.quantile(np.concatenate(reps),[.025,.975,.0125,.9875,.00625,.99375],axis=0)
    for j,row in enumerate(ledgers):
        for i,k in enumerate(("lo","hi","lo975","hi975","lo9875","hi9875")):
            row[k]=float(limits[i,j])
    return ledgers


def gates(paired,metrics):
    z={(x["prior"],x["group"],x["tag"]):x for x in metrics}
    out=[]
    for row in paired:
        ref=row["right"]
        if row["left"]!="R" or ref not in ("M","N","K","I"):
            continue
        p,c=row["prior"],row["mode"]
        base=c+"_"+ref
        left=c+"_R"
        diff=z[p,"main",left]["f1"]-z[p,"main",base]["f1"]
        fp=z[p,"low",left]["all_fp"]
        ci="9875" if ref in ("K","N") else "975"
        bar=row["hi"+ci]<0 and row["wins"]>=6
        out.append(dict(prior=p,mode=c,ref=ref,relative=row["relative"],delta=row["delta"],
                   lo=row["lo"+ci],hi=row["hi"+ci],ci=98.75 if ci=="9875" else 97.5,wins=row["wins"],
                   velocity=row["vel"],f1=diff,low_fp=fp,position=bar,passed=bar and row["vel"]<=.02 and diff>=-.01 and fp==0.))
    return out
