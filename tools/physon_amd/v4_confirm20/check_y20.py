"""Fresh non-test invariants. No admission based on the blind outcome."""
import torch
import numpy as np
from gate32 import R,read,digest
from import20 import models,previous_lock,sheets20,timed
from routes_y20 import system,motion,volume,plate,variants,integrate
from families20 import family,geometry,frames,probe_images
from rig13 import ImageSet
from parents20 import prior_view,packets
from fork17 import stop,resume
from safe20 import run,fork
from matched20 import adjusted
from actions19 import action,mount
from design_y20 import METHODS


def guard(part,seed):
    assert seed in (101,102)
    cfg=read(R/"strategy.json")["policy"]
    a=system(part,seed,False)
    checks=[]
    if part=="A":
        m,rig,_=geometry(0)
        j=0 if seed==101 else 3
        d=family(m,"A","dev",j)
        photo=probe_images(rig,d,"A","dev",j)
        images=frames(rig,d,"dev",j)
        z=motion(a,d,(photo,images),cfg)
        checks.append("chronology")
        none=lambda seq:[ImageSet(q.step,torch.zeros_like(q.rgb),torch.zeros_like(q.z)) for q in seq]
        blank=motion(a,d,(none(photo),{k:none(v) for k,v in images.items()}),cfg)
        for name in ("still","kick"):
            for mode in ("terminal","online"):
                np.testing.assert_array_equal(blank["values"][name+"_"+mode][:,:-2],
                                              blank["values"][name+"_off"][:,:-2])
        checks.append("no_image_no_write")
        n=z["paths"]+blank["paths"]
    if part=="B":
        j=0 if seed==101 else 3
        geom=geometry(j)
        m,rig,cut=geom
        d=family(m,"B","dev",j,forward=True,cut=cut)
        seq=probe_images(rig,d,"B","dev",j)
        z=volume(a,geom,d,seq,cfg)
        checks.append("immutable")
        p=d["prior"]
        states=variants(a,geom,p,seq,cfg)
        n=z["paths"]
        for key in ("notch","cycle"):
            packed,clock=timed(lambda:integrate(a,geom,p,states,key,METHODS["B"]),320)
            for name,est in states.items():
                target,public,posterior=mount(m,cut,p,est,key)
                single=action(target,public,posterior,a["net"],key)
                for col in ("x","v","first","contact","work","impulse"):
                    assert torch.equal(packed[name][col],single[col]),(key,name,col)
            n+=10
        checks.append("matched320")
        empty=[ImageSet(f.step,torch.zeros_like(f.rgb),torch.zeros_like(f.z)) for f in seq]
        choices=variants(a,geom,p,empty,cfg)
        for name,est in choices.items():
            assert all(torch.equal(est[k],x) for k,x in choices["prior"].items())
        checks.append("prior")
    if part=="P":
        d=sheets20.sheet("dev",(seed-101)*64)
        z=plate(a,d,cfg)
        n=z["paths"]
        for flag in (True,False):
            view=prior_view(d)
            frames2=packets(a[0],d,flag)
            checkpoint=stop(a,view,frames2)
            y=fork(checkpoint,a[-1],cfg["dynamic"])
            full=run(*a[:3],view,frames2,a[-1],cfg["dynamic"])
            for col in ("x","v","first","work","allowance","post_force","post_loss"):
                assert torch.equal(y[col],full[col])
            assert not y["violations"].any() and not checkpoint.record
            reference=resume(a,checkpoint,"LATCH",cfg["old"])
            control={name:reference[name].clone() for name in ("post_force","post_loss")}
            for val in control.values():
                val[:,32:]*=.7
            v1=adjusted(checkpoint,a[-1],cfg["paired"],reference)
            v2=adjusted(checkpoint,a[-1],cfg["paired"],control)
            assert torch.equal(v1["x"][:,:25],v2["x"][:,:25])
            assert torch.equal(v1["post_force"][:,:32],v2["post_force"][:,:32])
            n+=5
        checks.extend(("native","budget","irreversible","current_clock_only"))
    assert set(z["values"])==set(METHODS[part])
    assert all(np.isfinite(v).all() for v in z["values"].values())
    return dict(source="dev",part=part,seed=seed,status="PASS",strategy=digest(R/"strategy.json"),
                checks=checks,methods=list(z["values"]),work_units=64*n)
