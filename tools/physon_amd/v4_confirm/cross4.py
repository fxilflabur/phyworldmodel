"""Crossed, paired uncertainty over independent cases and training seeds, NumPy only."""
import numpy as np

BOOT=50000
RNG=2026124040
DIMS=("p8","p16","end","vel","window","window_velocity")


def resample(inputs,masks,comparisons,*,draws=BOOT,rng=RNG):
    """inputs: map of [families,seeds,measurements]. Each comparison shares cell indices."""
    names=[]
    diff=[]
    denominator=[]
    for a,b in comparisons:
        assert a[-2:]==b[-2:]
        y=inputs[a]
        x=inputs[b]
        assert y.shape==x.shape and x.shape[2]==len(DIMS)
        for i,key in enumerate(DIMS):
            good=masks[a[-2:]][:,min(3,i+1)] if i<2 else np.ones(len(x),bool)
            assert good.sum()>0
            z=y[:,:,i]-x[:,:,i]
            v=z[good].mean(0)
            ref=x[good,:,i].mean()
            names.append(dict(left=a,right=b,metric=key,n=int(good.sum()),seeds=x.shape[1],
                              base=float(ref),estimate=float(y[good,:,i].mean()),delta=float(v.mean()),
                              relative=float(v.mean()/ref),wins=int((v<0).sum()),families_better=int((z[good].mean(1)<0).sum())))
            diff.append(z*good[:,None])
            denominator.append(good)
    n,s,_=x.shape
    raw=np.stack(diff,axis=2)
    data=raw.reshape(n,-1)
    mask=np.stack(denominator,axis=1).astype(np.float64)
    gen=np.random.default_rng(rng)
    case=[]
    full=[]
    step=500
    assert draws%step==0
    for _ in range(draws//step):
        ids=gen.integers(0,n,(step,n))
        seeds=gen.integers(0,s,(step,s))
        counts=np.bincount((ids+n*np.arange(step)[:,None]).ravel(),minlength=step*n).reshape(step,n).astype(np.float64)
        den=counts@mask
        assert (den>0).all()
        vals=(counts@data).reshape(step,s,-1)/den[:,None,:]
        full.append(np.take_along_axis(vals,seeds[:,:,None],axis=1).mean(1))
        case.append(vals.mean(1))
    for name,arr in (("both",full),("cases",case)):
        quant=np.quantile(np.concatenate(arr),[.025,.975,.0125,.9875],axis=0)
        for j,row in enumerate(names):
            for col,key in enumerate(("lo","hi","lo975","hi975")):
                row[name+"_"+key]=float(quant[col,j])
    return names


def gates(rows,metrics,speed,main):
    result=[]
    for left,right in main:
        def pair(col):
            return next(v for v in rows if v["group"]=="nominal" and v["left"]==left and v["right"]==right and v["metric"]==col)
        def measure(who,key,group="nominal"):
            return float(next(v for v in metrics if v["group"]==group and v["name"]==who and v["h"]=="end")[key])
        def perf(who,key):
            return float(next(v for v in speed if v["name"]==who)[key])
        end=pair("end")
        f1_change=measure(left,"f1")-measure(right,"f1")
        velocity=float(pair("vel")["relative"])
        p16=float(pair("p16")["relative"])
        fp=measure(left,"fp","low")
        time_ratio=perf(left,"median")/perf(right,"median")
        mem_ratio=perf(left,"peak")/perf(right,"peak")
        support=float(end["both_hi975"])<0 and int(end["wins"])>=12
        quality=bool(support and velocity<=.02 and p16<=.02 and f1_change>=-.01 and fp==0)
        cost=bool(time_ratio<=2 and mem_ratio<=2)
        result.append(dict(candidate=left,old=right,origin=int(left[-2:]),relative=float(end["relative"]),
                           delta=float(end["delta"]),low=float(end["both_lo975"]),high=float(end["both_hi975"]),
                           wins=int(end["wins"]),p16=p16,velocity=velocity,f1_change=f1_change,
                           false_positive=fp,wall=time_ratio,memory=mem_ratio,position=support,
                           joint=quality,cost=cost,all_pass=quality and cost))
    return result
