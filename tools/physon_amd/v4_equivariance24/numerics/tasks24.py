"""Independent, unscored traces of where departures from equivariance enter the calculation."""
import torch
from env24 import SRC,ROOT,clock,sha
from joint24 import CONFIG,check_sources,models,SEEDS


def trace(app,nets,cfg,m,rig,p,frames):
    from world24 import observe,coefficients,pairs
    from signals24 import basis
    from network24 import make_features,predict
    from update24 import propose,update
    import network24,update24
    point={"step":"before","i":0}
    log={}
    def take(key,value,axis=None):
        log[key]=(value,axis)
    def save_reduce(value,axis,exact):
        out=old(value,axis,exact)
        # Compare a reduction against itself under reversal of its summands.
        if exact and value.size(axis)>2:
            alt=old(value.flip(axis),axis,exact)
            sensitivity.append((out-alt).abs().amax())
        point["i"]+=1
        return out
    sensitivity=[]
    old=network24.reduce_terms
    network24.reduce_terms=update24.reduce_terms=save_reduce
    try:
        phys=app.physics
        table=pairs(p["materials"],phys)
        take("pair",table,(1,2))
        signal=observe(m,rig,p,phys,frames,True)
        take("signal",signal)
        first=basis(m,p,phys,signal)
        for k,v in first.items(): take("sens_"+k,v,2 if k=="typed" else None)
        h=make_features(m,p,signal,first)
        z=predict(m,nets["set"],h,*cfg["set"])
        take("set_p",z["prob"],2)
        take("set_g",z["gaps"])
        mat=coefficients(m,p,z["prob"],table,False)
        take("set_pairs",mat)
        second=basis(m,p,phys,signal,z)
        for k,v in second.items(): take("res_"+k,v,2 if k=="typed" else None)
        delta,dg,mask=propose(m,z,p,nets["refined"],second)
        take("update_p",delta,2)
        take("update_g",dg)
        y=update(z["prob"],z["gaps"],mask,delta,dg,cfg["refined"])
        take("refined_p",y["prob"],2)
        take("refined_g",y["gaps"])
        mat=coefficients(m,p,y["prob"],table,False)
        take("final_pairs",mat)
        return log,torch.stack(sensitivity)
    finally:
        network24.reduce_terms=update24.reduce_terms=old


def compare(perm,a,b):
    inv=perm.argsort(1)
    differences={}
    for k,(l,axis) in a.items():
        r=b[k][0]
        if axis is not None:
            for ax in (axis if isinstance(axis,tuple) else (axis,)):
                dims=list(r.shape)
                s=[1]*r.ndim
                s[0],s[ax]=r.shape[0],r.shape[ax]
                r=r.gather(ax,inv.view(s).expand(*dims))
        differences[k]=(l-r).abs().flatten(1).amax(1)
    vals=torch.stack(list(differences.values())).cpu().numpy()
    return {k:dict(max=float(v.max()),count=int((v>0).sum())) for k,v in zip(differences,vals) if v.max()>0}


@torch.no_grad()
def diagnostic(item):
    from families24 import acquire
    from world24 import relabel
    p0=clock()
    start=item["offset"]
    assert start>=40000
    m,rig,p,ims,_,perm,_=acquire(models(101)[0],"inspect",item["mode"],start,64)
    order=perm[::2].repeat_interleave(2,0)
    q=relabel(p,order)
    rows=[]
    for seed in SEEDS:
        app,nets,cfg,_=models(seed)
        a,x=trace(app,nets,cfg,m,rig,p,ims)
        b,y=trace(app,nets,cfg,m,rig,q,ims)
        diff=compare(order,a,b)
        z=torch.maximum(x,y).cpu().tolist()
        sensitive={i:v for i,v in enumerate(z) if v!=0.}
        if diff or sensitive:
            print("TRACE",item["mode"],start,seed,diff,sensitive,flush=True)
        rows.append(dict(seed=seed,changed=diff,reversal=sensitive))
        del a,b
    return dict(offset=start,mode=item["mode"],seconds=clock()-p0,traces=rows,summary=[item["mode"],start,len(rows)])


def run(item):
    if not CONFIG: check_sources()
    assert item["version"]==SRC.name
    assert item["op"]=="trace"
    return diagnostic(item)
