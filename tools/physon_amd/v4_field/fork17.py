"""Verifiably share a stopped prefix without changing the original deployable forward paths."""
from copy import copy
from statistics import median
import torch
from support17 import Trace,BudgetTrace,OriginalTrace
from memory11 import Autonomous
from adjust14 import LoadAware
from probe16 import Reader
from inverse16 import decode


class Dense(Trace,Autonomous):
    pass


class Loading(Trace,LoadAware):
    pass


def stop(model,view,seq):
    m,base,entry,_=model
    w=BudgetTrace(m,base,entry,view)
    w.record=[]
    for packet in seq:
        w.advance(packet.frame)
        w.observe(packet)
    assert w.frame==48 and len(w.tape)==4 and not w.record and w.memory is None
    return w


def resume(model,branch,key,opt):
    if key=="HR":
        raise ValueError("HR has a distinct prefix")
    nets=model[-1]
    cls={"LATCH":OriginalTrace,"dense":Dense,"force":Loading}.get(key,BudgetTrace)
    w=cls.__new__(cls)
    # Tensors in the immutable prefix stay read-only. Subsequent mutable state is private.
    w.__dict__={k:copy(v) if isinstance(v,(list,dict)) else v for k,v in vars(branch).items()}
    w.ledger={k:v.clone() for k,v in branch.ledger.items()}
    w.faults=branch.faults.clone()
    if key in ("dense","force"):
        w.forecast=nets["old"]
        if key=="dense":
            w.parameters11=(0.,.45,.15,.0)
        else:
            w.parameters11=(0.,1.,.12,.0)
            w.bias,w.power,w.mix=.65,2.,.60
    if cls==BudgetTrace:
        w.net17=nets["kv" if key in ("coarse","swapped") else key]
        w.setting17=opt["coarse"] if key=="coarse" else opt["17"]
        w.swapped=key=="swapped"
    w.advance(64)
    y=w.output()
    if cls==BudgetTrace:
        y["budget"]=torch.stack(w.diagnostics,1)
        if (y["budget"][...,0]-y["budget"][...,2]).max()>1.e-3:
            raise RuntimeError("Invalid allocation")
    return y


def unique(model,prior,images,opt):
    # Only the nominal probes (same public initial conditions) are reusable.
    if not all(torch.equal(x[::2],x[1::2]) for x in prior.values()):
        raise ValueError("Distinct public scenarios cannot share probes")
    g,rig=model["geom"],model["rig"]
    session=Reader(g,rig,{k:v[::2].contiguous() for k,v in prior.items()},model["net"])
    session.batch*=2
    session.basis=session.basis.repeat_interleave(2,0)
    session.prior=[x.reshape(-1,3,g.m.n,3).repeat_interleave(2,0).flatten(0,1) for x in session.prior]
    for frame in images:
        session.frame(frame)
    x=session.finish()
    return x,decode(model["inverse"],x,model["prior"],opt["16"])


@torch.no_grad()
def proof(stage):
    from origin17 import C,packets,prior_view,timed,strict
    from outcome17 import system,options,call17,infer
    from select17 import sheet
    from families import make16
    from probe16 import pictures16
    strict()
    opt=options()
    model=system(stage,101,False)
    wall=C.now()
    if stage==16:
        d=make16(model["m"],"dev",0,32,False)
        series,_=pictures16(model["geom"],model["rig"],d,"dev",0)
        args=(model,d["prior"],series,opt)
        infer(*args)
        unique(*args)
        rows=[]
        for j in range(3):
            values={}
            for k,fn in ((("full",infer),("reuse",unique)) if j%2==0 else (("reuse",unique),("full",infer))):
                values[k]=timed(lambda:fn(*args),64)
            a,b=values["full"][0],values["reuse"][0]
            same=torch.equal(a[0],b[0]) and all(torch.equal(a[1][k],b[1][k]) for k in a[1])
            rows.append(dict(equal=same,full=values["full"][1],reuse=values["reuse"][1]))
        good=all(v["equal"] for v in rows)
        fast=median(v["reuse"]["seconds"] for v in rows)<.98*median(v["full"]["seconds"] for v in rows)
        return dict(stage=stage,rows=rows,enable=good and fast,source="dev",work_units=64*6,wall=C.now()-wall)
    d=sheet("dev")
    view=prior_view(d)
    m=model[0]
    seq=packets(m,d,True)
    call17(model,view,seq,"kv",opt)
    resume(model,stop(model,view,seq),"kv",opt)
    branch,cost=timed(lambda:stop(model,view,seq),64)
    rows=[]
    for key in ("LATCH","dense","force","coarse","self","bias","blind","kv","swapped"):
        slow,p=timed(lambda:call17(model,view,seq,key,opt),64)
        fast,q=timed(lambda:resume(model,branch,key,opt),64)
        keys=["x","v","first","cum","cause","violations","residual","work","post_loss","post_force"]
        if "budget" in slow:
            keys.append("budget")
        matched={k:torch.equal(slow[k],fast[k]) for k in keys}
        assert all(matched.values()),(key,matched)
        assert branch.frame==48 and not branch.record and not branch.snapshots and not branch.updates
        rows.append(dict(key=key,full=p,reuse=q,matched=matched))
        del slow,fast
    old=sum(v["full"]["seconds"] for v in rows)
    new=cost["seconds"]+sum(v["reuse"]["seconds"] for v in rows)
    return dict(source="dev",stage=stage,rows=rows,first=cost,slow=old,fast=new,enable=new<.98*old,
                work_units=64*len(rows)*2,wall=C.now()-wall)
