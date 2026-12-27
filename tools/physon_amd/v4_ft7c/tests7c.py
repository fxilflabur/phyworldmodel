"""Predeclared two-layer tests: same K trace for identification, independent rollouts for transfer."""
import numpy as np
from statistics7 import COLS,INDEX,PACK,P_INDEX,event_metrics,packet_metrics,average,CONDITIONS
SPLITS={"main":(0,256),"low":(256,320)}
CODES=("K","I","M","L","T","G","H")
TAGS=tuple(c+"_"+h for c in CONDITIONS for h in CODES)
FIXED=("E","k","c","brier","coverage_k","coverage_c","sd_k","sd_c","base_k","base_c","alive","unknown")
MATERIAL=(("H","G"),("H","T"),("H","L"),("G","L"),("T","L"))
MOTION=(("H","G"),("H","I"),("H","M"),("H","K"),("H","L"),("G","I"),("T","L"))


def compare(raw,fixed):
    rows=[]
    deltas=[]
    for kind,alternatives in (("material",MATERIAL),("motion",MOTION)):
        for c in CONDITIONS:
            for a,b in alternatives:
                left=c+"_"+a
                right=c+"_"+b
                if kind=="material":
                    x=fixed[left][:256,:,-1,0]
                    y=fixed[right][:256,:,-1,0]
                else:
                    x=raw[left][:256,:,0]
                    y=raw[right][:256,:,0]
                delta=x-y
                deltas.append(delta)
                rows.append(dict(kind=kind,mode=c,left=a,right=b,estimate=float(x.mean()),base=float(y.mean()),
                                 delta=float(delta.mean()),relative=float(delta.mean()/y.mean()),
                                 wins=int((delta.mean(0)<0).sum()),better=int((delta.mean(1)<0).sum())))
    mat=np.stack(deltas,2).reshape(256,-1)
    rng=np.random.default_rng(2026127350)
    draws=[]
    for i in range(100):
        ids=rng.integers(0,256,(500,256))
        seeds=rng.integers(0,8,(500,8))
        freq=np.bincount((ids+256*np.arange(500)[:,None]).ravel(),minlength=128000).reshape(500,256)
        means=(freq.astype(np.float64)@mat).reshape(500,8,-1)/256
        draws.append(np.take_along_axis(means,seeds[:,:,None],axis=1).mean(1))
    q=np.quantile(np.concatenate(draws),[.025,.975,.00625,.99375],axis=0)
    for i,z in enumerate(rows):
        z.update(lo=float(q[0,i]),hi=float(q[1,i]),lo9875=float(q[2,i]),hi9875=float(q[3,i]))
    return rows


def decide(paired,metrics):
    out=[]
    rows={(v["group"],v["tag"]):v for v in metrics}
    for v in paired:
        a,b,k,c=v["left"],v["right"],v["kind"],v["mode"]
        mat=k=="material"
        if a!="H" or b not in (("G","T") if mat else ("G","I")):
            continue
        base=rows["main",c+"_"+b]
        cand=rows["main",c+"_H"]
        velocity=None if mat else cand["vel"]/base["vel"]-1.
        f1=None if mat else cand["f1"]-base["f1"]
        fp=None if mat else rows["low",c+"_H"]["all_fp"]
        sign=v["hi9875"]<0 and v["wins"]>=6
        passed=sign and (mat or (velocity<=.02 and f1>=-.01 and fp==0.))
        out.append(dict(kind=k,mode=c,ref=b,relative=v["relative"],delta=v["delta"],lo=v["lo9875"],hi=v["hi9875"],
                        wins=v["wins"],ci=98.75,velocity=velocity,f1=f1,low_fp=fp,passed=passed))
    return out
