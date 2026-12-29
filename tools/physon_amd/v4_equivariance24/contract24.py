"""Exhaustive small-K controls, deliberately exposed cores and posterior/checkpoint tests."""
import torch
from itertools import permutations
import numpy as np
import copy
from env24 import runtime,ROOT,read,write,sha,numpy,save,clock
from families24 import acquire,KIND
from world24 import Mixture,relabel,move_mass,simulate,observe,coefficients,pairs,validate
from network24 import predict,make_features
from signals24 import basis
from compare24 import posterior,binary,existing
from checkpoint24 import encode,resume,exchange
from rig13 import ImageSet
from memory22 import drive


def expanded(d,copies):
    return {k:v.repeat_interleave(copies,0) for k,v in d.items()}


def expanded_images(frames,repeats):
    def stack(z):
        return z.reshape(-1,3,*z.shape[1:]).repeat_interleave(repeats,0).flatten(0,1)
    return [ImageSet(v.step,stack(v.rgb),stack(v.z)) for v in frames]


def compare(z,r):
    return float((z-r).abs().max())


def reject(fn):
    try: fn()
    except (ValueError,RuntimeError,AssertionError): return 1
    raise AssertionError("Malformed input was accepted")


def unmask(old,p):
    # Remove only one front layer. Every core ID and candidate interior edge survives unchanged.
    m=copy.copy(old)
    keep=old.right|(old.ref[:,0]<old.ref[:old.bound,0].max())
    ids=torch.where(keep)[0]
    old_to_new=torch.full((old.n,),-1,dtype=torch.long,device=m.device)
    old_to_new[ids]=torch.arange(len(ids),device=m.device)
    m.n=len(ids)
    m.bound=int((~old.right[ids]).sum())
    m.ref=old.ref[ids]
    m.keep=old.keep[ids]
    m.right=old.right[ids]
    m.mask=old.mask[ids]
    m.core=torch.where(m.mask)[0]
    m.faces=torch.where(~m.mask&~m.right)[0]
    m.axis=old_to_new[old.axis]
    retain=keep[old.a]&keep[old.b]
    m.a,m.b=old_to_new[old.a[retain]],old_to_new[old.b[retain]]
    m.rest=old.rest[retain]
    m.e=len(m.a)
    m.edges=torch.where(m.mask[m.a]&m.mask[m.b])[0]
    m.count=torch.bincount(torch.cat((m.a,m.b)),minlength=m.n).float()
    active=keep[old.i]
    m.i,m.j=old_to_new[old.i[active]],old_to_new[old.j[active]]
    m.nc=len(m.i)
    assert torch.equal(old.keep[old.core],m.keep[m.core])
    for before,after in ((old.a,m.a),(old.b,m.b)):
        assert torch.equal(old.keep[before[old.edges]],m.keep[after[m.edges]])
    q={k:(v if k=="materials" else v[:,ids].contiguous()) for k,v in p.items()}
    q["x"][:,m.bound:]-=m.axes(q)[:,None,0]
    validate(m,q)
    return m,q


class ContactCheck:
    def __init__(self,m):
        self.base=m
        self.integral=torch.zeros((),device=m.device,dtype=torch.double)
        self.reached=0
        self.inner=(m.mask[m.i])
    def __getattr__(self,k):
        return getattr(self.base,k)
    def scatter(self,v,i,j):
        if i is self.base.i:
            q=v.norm(dim=-1)*self.inner
            self.integral=self.integral+.01*q.double().sum(1)
        return self.base.scatter(v,i,j)


def strike(m,p,z,model,legacy):
    w=Mixture(m,p,model,z["prob"],z["absent"])
    if legacy:
        a=p["shell"][:,m.i].clamp_min(0)
        b=p["shell"][:,m.j]
        candidate=w.coeff[torch.arange(len(a),device=m.device)[:,None],a,b]
        w.spring,w.damping=candidate[...,2],candidate[...,3]
    w.m=ContactCheck(m)
    y=w.finish()
    return y,w.m.integral


def exposed(app,models,policy,mode,n,refined):
    m,rig,p,frames,hidden,perm,res=acquire(app,"inspect",mode,3200,n)
    label="refined" if refined else "set"
    state=posterior(app,m,rig,p,frames,models,policy,True,refined)[0][label]
    g,a=unmask(m,p)
    b=relabel(a,perm)
    z=dict(state,prob=move_mass(state["prob"],perm))
    ref,_=strike(g,a,hidden,None,False)
    result={}
    for key,flag in (("physical",False),("zero_index",True)):
        u,w= strike(g,a,state,app.physics,flag)
        v,r= strike(g,b,z,app.physics,flag)
        dx=(u["x"]-v["x"]).norm(dim=-1)
        result[key]=dict(discrepancy=compare(u["x"],v["x"]),delta_impulse=compare(w,r),
            struck=int((w>0).sum()),sensitivity=int((dx.flatten(1).amax(1)>1.e-5).sum()),
            cut_change=int((u["first"]!=v["first"]).any(1).sum()),mean_impulse=float(w.mean()),
            last=float(dx[:,-1,:g.bound].mean()),vs_ref=float((u["x"][:,-1,:g.bound]-ref["x"][:,-1,:g.bound]).norm(dim=-1).mean()),
            worst_residual=max(float(u["residual"].max()),float(v["residual"].max())))
    assert result["physical"]["struck"]>0
    return dict(mode=mode,n=n*2,removed=m.bound-g.bound,seed=app.seed,metrics=result,summary=result)


def exhaustive(app,models,policy,mode,n,refined):
    m,rig,p,ims,truth,_,res=acquire(app,"inspect",mode,5120,n)
    k=KIND[mode]
    device=m.device
    if k<=4:
        choices=torch.tensor(list(permutations(range(k))),device=device)
    else:
        rng=np.random.default_rng(4320624+k)
        distinct={tuple(range(k))}
        while len(distinct)<24:
            distinct.add(tuple(rng.permutation(k).tolist()))
        choices=torch.tensor([tuple(range(k))]+sorted(distinct-{tuple(range(k))}),device=device)
    r=len(choices)
    # Every physical specimen is presented with each encoding, on an identical batch execution path.
    perm=choices.repeat(2*n,1)
    q=relabel(expanded(p,r),perm)
    images=expanded_images(ims,r)
    name="refined" if refined else "set"
    a,raw=posterior(app,m,rig,q,images,models,policy,False,refined)
    z=a[name]
    y=simulate(m,q,app.physics,z,True,True)
    def center(v):
        return v[::r].repeat_interleave(r,0)
    def err(v):
        return compare(v,center(v))
    fields={}
    for label,arm in a.items():
        prob=move_mass(arm["prob"],perm.argsort(1))
        fields[label]=dict(mass=err(prob),gap=err(arm["gaps"]),hard=int((arm["absent"]!=center(arm["absent"])).sum()))
    base=encode(app,m,q,z,y["state"])
    moved=exchange(app,base,perm.argsort(1))
    continued=resume(app,moved)
    invalid=0
    if k>1:
        invalid+=reject(lambda:relabel(q,torch.zeros_like(perm)))
    invalid+=reject(lambda:validate(m,dict(q,true=truth)))
    invalid+=reject(lambda:observe(m,rig,p,app.physics,ims[::-1]))
    broken={k:v.copy() for k,v in base.items()}
    broken["s_first"].flat[0]=42.
    invalid+=reject(lambda:resume(app,broken))
    # Arbitrary masked pad positions do not enter the softmax or material context.
    aux=basis(m,q,app.physics,raw)
    d=make_features(m,q,raw,aux)
    pad=2
    v=dict(d,materials=torch.nn.functional.pad(d["materials"],(0,0,0,pad),value=.71),
           mask=torch.nn.functional.pad(d["mask"],(0,pad),value=False),
           typed=torch.nn.functional.pad(d["typed"],(0,0,0,0,0,pad),value=4.))
    extra=predict(m,models["set"],v,*policy["set"])
    assert not extra["prob"][:,:,k:].any()
    fields["padding"]=dict(mass=compare(extra["prob"][:,:,:k],a["set"]["prob"]),
                           gap=compare(extra["gaps"],a["set"]["gaps"]))
    if k==2:
        legacy=binary(app,m,q,existing(app,m,rig,q,images,False),True)
        fields["sorted"]=dict(mass=err(move_mass(legacy["prob"],perm.argsort(1))),gap=err(legacy["gaps"]))
    maxerr=dict(x=err(y["x"]),speed=err(y["v"]),force=err(y["force"]),first=err(y["first"]),
                impulse=err(y["impulse"]),observation=err(raw),resume=compare(y["x"][:,21:],continued["x"]),
                resume_first=compare(y["first"],continued["first"]))
    return dict(n=len(perm),permutations=len(choices),mode=mode,seed=app.seed,invalid=invalid,
        variations=fields,maximum=maxerr,summary=[mode,len(choices),fields[name],maxerr])


def contract(item):
    from study24 import enable_models,settings
    app,models=enable_models(item["seed"])
    policy=settings(item["tune"])
    refined="revision" in item
    if refined:
        from update24 import addon
        models["refined"],policy["refined"]=addon(item["seed"],item["revision"])
    operation=exposed if item.get("expose") else exhaustive
    return operation(app,models,policy,item["mode"],item["families"],refined)
