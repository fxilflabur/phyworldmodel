"""Development-only mechanism audit. Does not open holdout inputs."""
import copy
import dataclasses
import torch
import core32 as C
from gate32 import read,R,success
from inputs7 import data,PRIORS,FRAMES,load_core
from observer7 import prior_view,measure,features
from world4 import strict
from engine7 import World,predict
from physics4 import prepare_mesh
from calibrate7 import choice,score,calibration_files
from pilot7 import accelerated,packets,same,elapsed
from learn7 import reload_observer


def expect_error(fn):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError("invalid stream was accepted")


def checkpoint(w):
    # Forward steps replace their dynamic tensors. Only fault counters and containers are mutable.
    b=copy.copy(w)
    b.history=w.history.copy()
    b.logs=list(w.logs)
    b.faults=w.faults.clone()
    b.trace=[]
    return b


def stepcheck(m,net,obs,d,p,config):
    view=prior_view(d)
    visible=packets(m,d,True)
    first=visible[0]
    corrupt={k:v.clone() for k,v in d.items()}
    corrupt["x"][:,37:]=float("nan")
    corrupt["x"][:,33:36]=float("nan")
    corrupt["x"][:,36].masked_fill_(~first.seen[...,None],float("nan"))
    corrupt["first"][corrupt["first"]>144]=257
    corrupt["target"].fill_(float("nan"))
    corrupt["v"].fill_(float("nan"))
    corrupt["noise"][:,1:]=float("nan")
    alt=prior_view(corrupt)
    packet=measure(m,corrupt,36,True)
    assert all(torch.equal(a[k],b[k]) for a,b in zip(view,alt) for k in a)
    assert all(torch.equal(getattr(first,k),getattr(packet,k)) for k in ("seen","xy","known","broken"))
    one=predict(m,net,obs,view,[first],"M",config,stop=40)
    two=predict(m,net,obs,alt,[packet],"M",config,stop=40)
    assert same(one,two)["equal"]
    empty=dataclasses.replace(first,xy=torch.zeros_like(first.xy),seen=first.seen&False,
                              known=first.known&False,broken=first.broken&False)
    a=predict(m,net,obs,view,[empty],"M",config,stop=37)
    b=predict(m,net,None,view,[],"OPEN",config,stop=37)
    assert all(torch.equal(a[k],b[k]) for k in ("x","v","first","cum"))
    w=World(m,net,obs,*view,"M",config)
    expect_error(lambda:w.observe(first))
    w.advance(36)
    expect_error(lambda:w.observe(dataclasses.replace(first,broken=~first.known)))
    expect_error(lambda:w.observe(dataclasses.replace(first,xy=torch.full_like(first.xy,float("nan")))))
    w.observe(first)
    expect_error(lambda:w.observe(first))
    initial_state=w.hidden.clone()
    count=w.evidence.clone()
    posterior=w.posterior.clone()
    reduced=checkpoint(w)
    reduced.use_material=False
    ref=reduced.advance(37,True)[0]
    updated=w.advance(37,True)[0]
    assert torch.equal(updated[4],ref[4])
    gap=[float((updated[j]-ref[j]).abs().max()) for j in (0,1,2,6)]
    assert all(v>0 for v in gap),gap
    assert not updated[3][first.broken].any()
    w.advance(40)
    assert torch.equal(w.hidden,initial_state) and torch.equal(count,w.evidence) and torch.equal(posterior,w.posterior)
    expect_error(lambda:w.observe(first))
    reset=checkpoint(w)
    reset.path="RESET"
    w.observe(visible[1])
    reset.observe(visible[1])
    assert torch.equal(w.x,reset.x) and torch.equal(w.v,reset.v)
    repeated=w.evidence>1
    changed=(w.posterior-reset.posterior).abs().amax(-1)
    effect=float(changed[repeated].mean())
    assert effect>0
    return dict(hidden_blocked=True,empty_equal=True,invalid_rejected=5,silent_static=True,cut_force_zero=True,
                compared_live=True,proof_count=int(repeated.sum()),memory_effect=effect,
                sensitivity=dict(zip(("stiffness","risk","force","velocity"),gap)))


@torch.no_grad()
def audit(seed):
    assert seed in (101,102) and not (R/"lock.json").exists()
    success("train",16)
    assert calibration_files()==read(R/"fusion.json")["mapping"]
    strict()
    m=prepare_mesh(C.Mesh())
    d=data("dev")
    view=prior_view(d)
    pkt=packets(m,d,True)
    results={}
    for p in PRIORS:
        rule=choice(p)
        base=load_core(p,seed)
        model=load_core(p,seed,accelerated())
        obs=reload_observer(p,seed)
        proof=stepcheck(m,model,obs,d,p,rule)
        a=predict(m,base,obs,view,pkt,"M",rule)
        b=predict(m,model,obs,view,pkt,"M",rule)
        eq=same(a,b)
        assert eq["equal"]
        del a,b
        log={}
        for key in ("N","I","KONLY","RISK","RESET","M"):
            y,t=elapsed(lambda:predict(m,model,obs,view,pkt,key,rule))
            log[key]=dict(timing=t,**score(y,d))
            del y
        results[p]=dict(guard=proof,parity=eq,development=log)
        print("AUDIT",p,seed,proof,eq["equal"],flush=True)
    return dict(seed=seed,source="dev",paths=results,status="PASS",work_units=64*8*2)
