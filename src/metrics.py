"""W15 source-level judgement. Lower errors are better. No threshold fitting."""
import numpy as np
from design import SEEDS,job,alljobs,SIZES,WIDTHS,ARMS
FIELDS=['brier','speed','lid','impact_ms','direction','breaking_error','late_x','rail_mm','absolute_dir','miss','false','reversions']
GUARD=['speed','lid','impact_ms','direction']
def direction(v):
    return (v>.10).astype(int)-(v<-.10).astype(int)
def probability(v):
    return 1/(1+np.exp(-v.astype('f8').clip(-60.,60.)))
def first(logit):
    return np.where((logit>=0).any(-1),((logit>=0).argmax(-1)+1)*40,-1)
def evt(pred,real):
    hit=(pred>=0)&(real>=0);false=(pred>=0)&(real<0);miss=(pred<0)&(real>=0)
    d=np.abs(pred-real)/.96
    return np.where(hit,d,6000.*(miss|false)),dict(hits=int(hit.sum()),false=int(false.sum()),miss=int(miss.sum()),
        neither=int(((pred<0)&(real<0)).sum()),conditional_ms=float(d[hit].mean())if hit.any() else None)
def pairs(truth,estimate,final):
    # All within-speed opposite pairs. Orientation = held minus released.
    g=final.reshape(-1,4,4)>0
    mask=(~g[:,:,:,None])&g[:,:,None,:]
    def dx(x):
        end=x[:,:16,-1,4].reshape(-1,4,4)
        return direction(end[:,:,:,None]-end[:,:,None,:])
    actual=dx(truth);p=dx(estimate)
    count=mask.sum(axis=(1,2,3));err=((actual!=p)&mask).sum(axis=(1,2,3))
    return np.divide(err,count,out=np.full(len(g),np.nan),where=count>0),dict(pairs=int(count.sum()),eligible=int((count>0).sum()),incorrect=int(err.sum()),
          true_direction=[int(((actual==i)&mask).sum())for i in [-1,0,1]])
def measure(pred,y,stamp):
    assert y.shape==pred.shape and y.shape[1:]==(23,144,7) and np.isfinite(pred).all()
    truth=y[:,:16,-1,6];p=probability(pred[:,:16,-1,6])
    impact=first(pred[:,:,:,5]);broke=first(pred[:,:,:,6])
    moment,hit=evt(impact,stamp[:,:,0]);_,br=evt(broke,stamp[:,:,1])
    signed,flip=pairs(y,pred,truth)
    i=np.arange(len(y))[:,None];j=np.arange(16)[None,:]
    k=np.maximum(0,np.ceil(stamp[:,:16,1]/40).astype(int)-1)
    def direct(t):return direction(t[:,:16,-1,4]-t[i,j,k,4])
    m=truth>0;den=m.sum(1)
    absolute=np.divide(((direct(y)!=direct(pred))&m).sum(1),den,out=np.full(len(y),np.nan),where=den>0)
    e=np.abs(pred[:,:,:,:5]-y[:,:,:,:5]).astype('f8')
    stats=dict(brier=np.square(truth-p).mean(1),speed=e[:,:,:,1].mean((1,2)),lid=e[:,:,:,3].mean((1,2))*180/np.pi,
               impact_ms=moment.mean(1),direction=signed,breaking_error=((p>=.5)!=truth).mean(1),
               late_x=np.sqrt((e[:,:,72:,0]**2).mean(2)).mean(1),rail_mm=1000*e[:,:,:,2].mean((1,2)),absolute_dir=absolute,
               miss=((impact<0)&(stamp[:,:,0]>=0)).sum(1),false=((impact>=0)&(stamp[:,:,0]<0)).sum(1),
               reversions=(((pred[:,:,:-1,6]>=0)&(pred[:,:,1:,6]<0)).sum((1,2))))
    neg=[]
    for idx in (20,21,22):
        neg.append(dict(contact=int((impact[:,idx]>=0).sum()),released=int((pred[:,idx,-1,6]>=0).sum()),
                        true_contact=int((stamp[:,idx,0]>=0).sum()),true_release=int((stamp[:,idx,1]>=0).sum())))
    return dict(by_source={k:[float(z)if np.isfinite(z)else None for z in stats[k]]for k in FIELDS},
                impact=hit,release=br,direction=flip,negative=neg,
                tp=int(((p>=.5)&(truth==1)).sum()),fp=int(((p>=.5)&(truth==0)).sum()),
                fn=int(((p<.5)&(truth==1)).sum()),tn=int(((p<.5)&(truth==0)).sum()))
def coverage(t,stamp):
    real=t[:,:16,-1,6].reshape(-1,4,4).astype(int)
    a=real.sum(1);b=real.sum(2);mixedA=((a>0)&(a<4));mixedB=((b>0)&(b<4))
    n=len(t)
    neg=[dict(contact=int((stamp[:,k,0]>=0).sum()),released=int((stamp[:,k,1]>=0).sum()))for k in (20,21,22)]
    okneg=int((stamp[:,20,0]<0).sum()),int(((stamp[:,21,0]>=0)&(stamp[:,21,1]<0)).sum()),int(((stamp[:,22,0]>=0)&(stamp[:,22,1]<0)).sum())
    loads=real.sum((0,2));strengths=real.sum((0,1));both=int((mixedA.any(1)&mixedB.any(1)).sum())
    return dict(n=n,load_count=loads.tolist(),strength_count=strengths.tolist(),table=real.sum(0).tolist(),
            same_seam=int(mixedA.sum()),same_load=int(mixedB.sum()),both=both,negatives=neg,negative_ok=okneg,rigid_released=int((stamp[:,16:20,1]>=0).sum()),
            ok=bool(min(okneg)>0 and both>=n/2 and np.all((loads>0)&(loads<4*n)&(strengths>0)&(strengths<4*n))))
def rule(y):
    return (1-y[:,:16,-1,6]).mean(1).tolist()
def decide(records,reference,valid,learning):
    assert set(records)==set(alljobs())and len(reference)==192
    rng=np.random.Generator(np.random.PCG64(4515199))
    ids=rng.integers(0,len(reference),size=(10000,len(reference)))
    counts=np.zeros_like(ids,dtype='f8')
    np.add.at(counts,(np.arange(len(ids))[:,None],ids),1.)
    def summarize(x):
        v=np.asarray(x,dtype='f8');mask=np.isfinite(v[0]);assert np.all(np.isfinite(v)==mask[None,:])
        if not mask.any():return None
        values=v[:,mask];mean=values.mean(0)
        draw=(counts[:,mask]@mean)/np.maximum(counts[:,mask].sum(1),1)
        l,h=np.quantile(draw,[.025,.975])
        return dict(mean=float(mean.mean()),lo=float(l),hi=float(h),seeds=values.mean(1).tolist(),n=int(mask.sum()),worst=float(mean.max()))
    data={'R':{'brier':np.tile(reference,(3,1))}}
    for arm in ARMS:
        for n in SIZES:
            for w in WIDTHS:
                data[f'{arm}{n}x{w}']={k:np.array([records[job(arm,n,w,sd)]['by_source'][k]for sd in SEEDS],dtype='f8')for k in FIELDS}
    table={k:{s:summarize(x)for s,x in v.items()}for k,v in data.items()}
    focus=data['K768x320']
    refs=['C768x320','R','S768x320','K768x96','K96x320']
    comp={k:{s:summarize(focus[s]-v)for s,v in data[k].items()}for k in refs}
    def benefit(key,need):
        g=comp[key]['brier']
        return bool(g and g['hi']<0 and sum(n<0 for n in g['seeds'])>=need)
    protect={tag:[k for k in GUARD if not comp[tag][k] or comp[tag][k]['lo']>0]for tag in ('C768x320','K768x96')}
    curves=[learning[job('K',768,320,seed)] for seed in SEEDS]
    improving=sum(q[-1]['brier']<q[0]['brier']for q in curves)
    gates=dict(data=valid,control=benefit('C768x320',3),switch=benefit('R',3),capacity=benefit('K768x96',2),
               sample=benefit('K96x320',2),trend=improving>=2,protect=not any(protect.values()))
    return dict(verdict='CONTINUE'if all(gates.values())else 'STOP',gates=gates,regressions=protect,improved_dev=improving,
                table=table,paired=comp)
