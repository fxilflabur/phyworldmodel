"""Paired resampling of configurations and independently trained trajectories.

Inputs have shape [N,16,2]. Each configuration and seed replicate is shared
by all methods and horizons, but censoring denominators are horizon specific.
"""
import numpy as np

DRAWS=50000
RNG=2026123433
ARMS=("record19","A019","risk19","A032","hybrid32")
HORIZONS=("before","after8","after16","end")
COMPARISONS=(("A019","record19"),("risk19","A019"),("hybrid32","A032"))
TARGETS=(("risk19","A019"),("hybrid32","A032"))


def paired(errors,valid):
    picks=[]
    names=[]
    for h,t in enumerate(HORIZONS):
        for left,right in COMPARISONS:
            at=int(left[-2:])
            good=valid[at][:,h]
            for col,metric in enumerate(("pos","vel")):
                a=errors[left][:,:,h,col]
                b=errors[right][:,:,h,col]
                assert a.shape==b.shape==(256,16) and good.sum()>0
                base=b[good].mean()
                d=a-b
                picks.append(d*good[:,None])
                per_seed=d[good].mean(0)
                names.append(dict(origin=at,h=t,left=left,right=right,metric=metric,n=int(good.sum()),
                                  estimate=float(a[good].mean()),base=float(base),delta=float(per_seed.mean()),
                                  relative=float(per_seed.mean()/base),wins=int((per_seed<0).sum()),
                                  family_wins=int((d[good].mean(1)<0).sum()),
                                  primary=int((left,right) in TARGETS and t=="end" and metric=="pos")))
    raw=np.stack(picks,axis=2)
    masks=np.stack([valid[z["origin"]][:,HORIZONS.index(z["h"])] for z in names],axis=1).astype(float)
    rng=np.random.default_rng(RNG)
    case=[]
    full=[]
    seed_only=[]
    initial=raw.sum(0)/masks.sum(0)[None]
    flat=raw.reshape(256,-1)
    offsets=np.arange(500)[:,None]
    for _ in range(DRAWS//500):
        ix=rng.integers(0,256,(500,256))
        seeds=rng.integers(0,16,(500,16))
        w=np.bincount((ix+256*offsets).ravel(),minlength=500*256).reshape(500,256).astype(float)
        den=w@masks
        assert (den>0).all()
        block=(w@flat).reshape(500,16,len(names))/den[:,None,:]
        full.append(np.take_along_axis(block,seeds[:,:,None],axis=1).mean(1))
        case.append(block.mean(1))
        seed_only.append(initial[seeds].mean(1))
    for kind,samples in (("both",full),("cases",case),("seeds",seed_only)):
        quant=np.quantile(np.concatenate(samples),[.025,.975,.0125,.9875],axis=0)
        for j,row in enumerate(names):
            for col,key in enumerate(("lo","hi","lo975","hi975")):
                row[kind+"_"+key]=float(quant[col,j])
    return names


def judge(pairs,metrics,speed):
    gates=[]
    for name,base in TARGETS:
        def pair(h,metric):
            return next(z for z in pairs if z["left"]==name and z["right"]==base and z["h"]==h and z["metric"]==metric)
        def point(key,group,k):
            return float(next(z for z in metrics if z["path"]==key and z["h"]=="end" and z["group"]==group)[k])
        def performance(key,k):
            return float(next(z for z in speed if z["path"]==key)[k])
        end=pair("end","pos")
        fdelta=point(name,"test","f1")-point(base,"test","f1")
        fp=point(name,"low","fp")
        time_ratio=performance(name,"median")/performance(base,"median")
        memory_ratio=performance(name,"peak")/performance(base,"peak")
        pos16=pair("after16","pos")["relative"]
        vel=pair("end","vel")["relative"]
        support=end["both_hi975"]<0 and end["wins"]>=12
        quality=pos16<=.02 and fp==0
        if name=="risk19":
            quality=quality and vel<=.02 and fdelta>=-.01 and time_ratio<=1.5 and memory_ratio<=2.
        else:
            quality=quality and vel<=.05 and fdelta>=0
        gates.append(dict(path=name,control=base,delta=end["delta"],relative=end["relative"],wins=end["wins"],
                          lo=end["both_lo975"],hi=end["both_hi975"],position16=pos16,terminal_velocity=vel,
                          f1_change=fdelta,low_fp=fp,time_ratio=time_ratio,memory_ratio=memory_ratio,
                          support=bool(support),constraints=bool(quality),replicated=bool(support and quality)))
    return gates
