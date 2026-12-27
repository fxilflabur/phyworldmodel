"""Dry-run the complete scoring grid on training-independent development data."""
import numpy as np
import torch
from gate32 import W,R,read,digest
from parents20 import ancestors,prior_view,packets
from routes20 import load_models,motion,internal,plane,online
from families20 import geometry,design,family,frames,probe_images
from actions19 import action,mount
from grid19 import observe
from layout20 import METHODS
from mechanics20 import run_volume
from interior19 import estimate,default
from monitor18 import Online,predicted,decisions
from trust17 import Adaptive
from rig13 import ImageSet
from fork17 import stop,unique
from policy20 import branch,run_sheet
from sheets20 import sheet
from volume13 import DATES


def invalid(fn):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError("Accepted invalid inputs")


def check_motion(a,d,images,policy):
    probes,views=images
    p=d["prior"]
    g,rig,base=a["geom"],a["rig"],a["net"]
    _,est=unique(a,p,probes,a["pre"])
    out,tape=predicted(g,rig,base,p,est,views)
    t=d["shock"][:,:1]
    before=t>=t.new_tensor(DATES)[None]
    assert torch.equal(tape["still"][before],tape["kick"][before])
    changed=tape["kick"].clone()
    changed[:,5:]=0.
    y=a["gate"](tape["kick"])
    assert torch.equal(y[:,:5],a["gate"](changed)[:,:5])
    maxdiff=0.
    for j in range(1,9):
        z=a["gate"](tape["kick"][:,:j])[:,-1]
        maxdiff=max(maxdiff,float((z-y[:,j-1]).abs().max()))
    assert maxdiff<3.e-5
    w=Online(g,rig,base,p,est,a["local"],a["gate"],policy["alarm"])
    invalid(lambda:w.frame(views["kick"][1]))
    for i in views["kick"]:
        w.frame(i)
        invalid(lambda:w.frame(i))
    v=w.finish()
    flags=decisions(tape["kick"],y,policy["alarm"],"learned")[0]
    assert torch.equal(v["monitor"][...,0].bool(),flags)
    assert (v["local"][:,:,150:]==0.).all()
    invalid(w.finish)
    empty=[ImageSet(f.step,torch.zeros_like(f.rgb),torch.zeros_like(f.z)) for f in views["kick"]]
    blank=online(a,p,est,empty,policy)
    assert not blank["local"].any()
    for k in ("x","v","first","impulse"):
        assert torch.equal(out[k],blank[k]),k
    return dict(chronological=True,missing=True,no_future=True,logit_gap=maxdiff,
                matched=True,triggered=int(flags.any(1).sum()),strike_unmodified=True)


def check_volume(a,d,pics,geom,policy):
    m,rig,cut=geom
    p=d["prior"]
    signal=observe(m,rig,p,a["net"],pics,True)
    z=estimate(m,a["field"],signal,p,policy["prior"],policy["decode"])
    empty=estimate(m,a["field"],signal*0,p,policy["prior"],policy["decode"])
    q=default(m,len(signal),policy["prior"],policy["decode"])
    assert all(torch.equal(empty[k],q[k]) for k in q)
    invalid(lambda:m.validate(dict(p,field=d["field"])))
    clear=dict(p,shell=p["shell"].clamp_min(0))
    invalid(lambda:m.validate(clear))
    initial={k:s.clone() for k,s in z.items()}
    plain=action(m,p,z,a["net"],"strike")
    direct=run_volume(m,p,z,a["net"],"strike")
    for key in ("x","v","energy","work","first","contact","impulse"):
        assert torch.equal(plain[key],direct[key]),key
    assert (direct["pair"]*(direct["first"][:,None]<=torch.arange(160,device=m.device)[None,:,None])).max()==0.
    assert not ((direct["loss"]!=0.)&(direct["loss"]!=1.)).any()
    g,p2,other=mount(m,cut,p,z,"notch")
    assert g.n<m.n and g.e<m.e and torch.equal(m.core_id,cut.core_id)
    assert torch.equal(m.u,g.u) and torch.equal(m.w,g.w) and z is other
    assert all(torch.equal(initial[k],z[k]) for k in z)
    # Verify the velocity kick in a separate action did not mutate the stored initial world.
    v0=p["v"].clone()
    trial=action(m,p,z,a["net"],"cycle")
    assert torch.equal(p["v"],v0) and not trial["violations"].any()
    assert trial["jumps"].shape[1]==4 and not trial["impulse"].any()
    # Independent check of actual structural force at the initial instant.
    from bodies10 import public_frame
    first=m.world(p,a["net"],z["material"],z["absent"])
    token,st,unit,op=public_frame(m,first.x,first.v,first.live)
    strength,crit,vis=a["net"].response(first.mat,token[:,:,None].expand(-1,-1,4,-1).contiguous())
    raw=(strength*st+vis*op)*first.live
    torch.testing.assert_close(raw.abs(),direct["pair"][:,0],atol=1.e-5,rtol=1.e-5)
    return dict(deferred=True,undeclared=True,conservative=True,pose=True,matched=True,unmodified=True,
                volume=m.n,cut=g.n,edges=m.e,remains=g.e,core=len(m.core),links=len(m.edges))


def check_plane(model,d,policy):
    view=prior_view(d)
    m=model[0]
    for flag in (False,True):
        seq=packets(m,d,flag)
        base=stop(model,view,seq)
        fast=branch(base,model[-1],policy["plane"])
        slow=run_sheet(*model[:3],view,seq,model[-1],policy["plane"])
        for k in ("x","v","first","cause","work","post_loss","post_force","allowance"):
            assert torch.equal(fast[k],slow[k]),k
        assert not (fast["post_force"]*(fast["first"][:,None]<=torch.arange(192,256,device=fast["x"].device)[None,:,None])).any()
        if not flag:
            assert all(not t.known.any() and not t.broken.any() for t in seq)
        assert not fast["violations"].any()
    return dict(matched=True,zero_dead=True,coverage=True,known=True)


def verify(part,seed):
    assert seed in (101,102)
    opt=read(R/"strategy.json")["policy"]
    a=load_models(part,seed)
    if part=="A":
        i=0 if seed==101 else 3
        m,rig,_=geometry(0)
        d=family(m,"A","dev",i)
        photos=(probe_images(rig,d,"A","dev",i),frames(rig,d,"dev",i))
        audit=check_motion(a,d,photos,opt)
        trial=motion(a,d,photos,opt)
    elif part=="B":
        i=0 if seed==101 else 3
        geom=geometry(i)
        m,rig,cut=geom
        d=family(m,"B","dev",i,forward=True,cut=cut)
        pics=probe_images(rig,d,"B","dev",i)
        audit=check_volume(a,d,pics,geom,opt)
        trial=internal(a,geom,d,pics,opt)
    else:
        d=sheet("dev",64*(seed-101))
        audit=check_plane(a,d,opt)
        trial=plane(a,d,opt)
    assert all(np.isfinite(z).all() for label in ("values","series") for z in trial[label].values())
    return dict(source="dev",part=part,seed=seed,policy=digest(R/"strategy.json"),audit=audit,
             status="PASS",routes=list(trial["values"]),costs=trial["logs"],work_units=64*trial["forward"])
