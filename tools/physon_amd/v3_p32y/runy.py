"""Matched single-card pilot and clean confirmatory entry points."""
import torch
import core32 as C
from panel import dependencies
from datax import calibration_data,restored
from run32 import configure
from engine32 import forecast,user_inputs,Mode
from advance import hybrid
from sampling import prepared_inputs,trajectories,ensemble
from inspectx import physical_settings,same_motion,timed


@torch.no_grad()
def pilot(seed):
    configure()
    dependencies()
    started=C.now()
    m=C.Mesh()
    nets,cfg=restored("D",seed)
    p,beta=physical_settings(cfg)
    d=calibration_data()
    elapsed=C.now()-started
    trace=[]
    for at in (76,128):
        view=user_inputs(d,at)
        args=(m,nets,*view,at)
        actual,t1=timed(lambda:forecast(*args,Mode(True),**p,beta=beta))
        matched,t2=timed(lambda:hybrid(*args,p,beta,use_estimate=False))
        assert same_motion(matched,actual) and torch.equal(matched["first"],actual["first"])
        del actual,matched
        y,t3=timed(lambda:hybrid(*args,p,beta))
        # Poison any future state. In the motion-only arm also erase the entire damage channel.
        changed={k:v.clone() for k,v in d.items()}
        for field in ("x","damage","v"):
            changed[field][:,at+1:]=0.
        changed["first"][changed["first"]>at]=at+1
        corrupted=user_inputs(changed,at)
        check,t4=timed(lambda:hybrid(m,nets,*corrupted,at,p,beta))
        assert same_motion(check,y) and torch.equal(check["first"],y["first"])
        del check,y
        obs,full=prepared_inputs(m,*view,at,True)
        _,hidden=prepared_inputs(m,*view,at,False)
        changed["damage"].zero_()
        _,masked=prepared_inputs(m,*user_inputs(changed,at),at,False)
        assert torch.equal(hidden.mid,masked.mid) and not masked.measured.any()
        trace.append(dict(origin=at//4,match=True,blocked=True,hidden=True,times=[t1,t2,t3,t4],
                          informative=int(full.measured.sum()),mean_interval=float((full.hi-full.lo).mean())))
        del changed
    obs,post=prepared_inputs(m,*view,128,True)
    drive=view[1]
    # Four different materials for each origin, no replacement or padding.
    _,_=trajectories(m,obs,drive,128,post,634,4,4,stop=136)
    profiles=[]
    previous=None
    for chunk in (1,4):
        torch.cuda.reset_peak_memory_stats()
        t=C.now()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        v,peak=trajectories(m,obs,drive,128,post,634,4,chunk)
        b.record()
        e=C.now()-t
        match=previous is None or all(torch.equal(previous[k],v[k]) for k in v)
        profiles.append(dict(chunk=chunk,n=256,unique_sources=64,match=match,wall_s=e,rate=256/e,
                             gpu_ms=a.elapsed_time(b),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                             residual=peak.tolist()))
        if not match:
            profiles[-1].update(max_x=float((previous["x"]-v["x"]).abs().max()),
                                mismatches=int((previous["first"]!=v["first"]).sum()))
        previous=v
        del v
    del previous
    chosen=4 if profiles[1]["match"] and profiles[1]["rate"]>profiles[0]["rate"]*1.02 else 1
    torch.cuda.reset_peak_memory_stats()
    t=C.now()
    out,err,b,prob=ensemble(m,*view,128,True,634,chosen)
    full_s=C.now()-t
    assert len(out)==5 and prob.shape==view[0]["first"].shape
    assert torch.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
    return dict(status="PASS",n=64,work_units=64,source="cal",load_s=elapsed,trace=trace,profile=profiles,
                chunk=chosen,full_s=full_s,full_mib=torch.cuda.max_memory_allocated()/2**20,
                elapsed_s=C.now()-started,full_residual=err.tolist())


def compare(arm,seed):
    from confirmation import evaluate
    return evaluate(arm,seed)


def estimate(seed):
    from confirmation import material_study
    return material_study(seed)
