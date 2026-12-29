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
    if item["op"]=="trace":
        return diagnostic(item)
    if item["op"]=="numerical_bench":
        rows=[paired(item["mode"],"inspect",52000+i*64,n,SEEDS[:1]) for i,n in enumerate((8,32,64))]
        return dict(rows=rows,summary=[r["summary"] for r in rows])
    assert item["op"]=="numerical"
    n={"long":512,"trio":512,"base":64,"cross":64,"tie":64,"five":64,"more":64}[item["mode"]]
    pos=item["offset"]-30000
    assert pos%64==0 and 0<=pos<n
    return paired(item["mode"],"final",item["offset"],64,SEEDS)


@torch.no_grad()
def paired(mode,stage,offset,n,seeds):
    from env24 import numpy,save
    from joint24 import LOCKS,prefix,audit
    from families24 import acquire
    from world24 import Mixture,relabel
    from compare24 import posterior
    from refine22 import SplitMesh,refine
    from score25 import actions,run as futures,score
    from state_m import lift_state
    from sums24 import two_part
    torch.cuda.reset_peak_memory_stats()
    timing={}
    started=clock()
    app=models(seeds[0])[0]
    m,rig,p,images,hidden,perm,err=acquire(app,stage,mode,offset,n)
    order=perm[::2].repeat_interleave(2,0)
    assert (order!=torch.arange(order.size(1),device=order.device)).any(1).all()
    q=relabel(p,order)
    g=SplitMesh(m)
    ref0,_=refine(g,Mixture(m,p,None,hidden["prob"],hidden["absent"]))
    del hidden
    ref0.advance(80)
    ref=futures(g,ref0,actions(g,p))
    residual=float(err.max())
    timing["setup"]=clock()-started
    data={}
    def record(prefix,stats):
        for k,v in stats.items():
            data.setdefault(prefix+"_"+k,[]).append(v)
    def solve(pub,flag):
        t=clock()
        with two_part(flag=="stable"):
            est=posterior(app,m,rig,pub,images,nets,cfg,True,True)[0]["refined"]
        u=clock()
        w,_=prefix(m,pub,app,est)
        z,book=lift_state(net,g,pub,est,w)
        assert torch.equal(z.first,w.first[:,g.parent]) and torch.equal(z.live,w.live[:,g.parent])
        result=futures(g,z,actions(g,pub))
        timing[flag+"_inverse"]=timing.get(flag+"_inverse",0.)+u-t
        timing[flag+"_rollout"]=timing.get(flag+"_rollout",0.)+clock()-u
        return (est,w,z,result),book
    for seed in seeds:
        app,nets,cfg,net=models(seed)
        lv={}
        # Counterbalance order across seeds. Each version sees the same public tensor bytes.
        for flag in (("stable","original") if seed%2==0 else ("original","stable")):
            normal,ledger=solve(p,flag)
            changed,_=solve(q,flag)
            record(flag+"_perm",audit(order,normal,changed))
            lv[flag]=normal
            stats,r=score(g,normal[1],ledger,normal[2],ref0,normal[3],ref)
            residual=max(residual,r,*(float(t["residual"].max()) for t in changed[3]))
            record(flag,{k:v for k,v in stats.items() if k in ("position","free","response","new","new_ref","time_match",
                                                        "mass","center","linear","angular","kinetic","jump","proxy")})
            del changed
        same=torch.arange(order.size(1),device=order.device).repeat(len(order),1)
        record("across",audit(same,lv["original"],lv["stable"]))
        del lv,normal
    assert residual<=2.e-5
    values={k:numpy(torch.stack(v)) for k,v in data.items()}
    assert all(v.shape==(len(seeds),2*n) and torch.isfinite(torch.as_tensor(v)).all() for v in values.values())
    info=dict(source=sha(SRC/"manifest.json"),stage=stage,mode=mode,offset=offset,n=n,pins=LOCKS,seeds=list(seeds),
              residual=residual,seconds=clock()-started,peak=torch.cuda.max_memory_allocated()/2**20,phase=timing)
    info["summary"]=[mode,n,round(2*n*len(seeds)/info["seconds"],3),round(info["peak"],2)]
    if stage=="final":
        f=ROOT/"products/precision"/f"{mode}_{offset:05d}.npz"
        save(f,**values)
        info.update(file=f.name,sha=sha(f))
    return info
