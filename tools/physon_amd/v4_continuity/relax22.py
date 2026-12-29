"""Continue the real unloaded FT10 state until a measured rest window, then apply identical loads.

This supplementary check never edits the original trajectory and never zeroes a moving board.
"""
from pathlib import Path
import numpy as np
import torch
from common import ROOT,RECEIPT,load,save,read,write,sha,numpy,runtime,timed
from glass22 import Glass,capture,settle,METRICS,STATE,START,source,membership

SINGLE=("release",)
THRESHOLDS=dict(speed=1.e-5,force=1.e-4,drift=1.e-5,window=500)


def restore_first(w,data,index=0):
    z={k:torch.as_tensor(data[k] if k=="clock" else data[k][index:index+1],device=w.m.device) for k in STATE}
    w.restore(z)
    for k,v in z.items():
        assert torch.equal(getattr(w,k),v)


def check(w,log):
    for name in ("invalid","dead_force","anchor_shift"):
        assert not log[...,METRICS.index(name)].any()
    assert np.isfinite(log).all()
    assert log[...,METRICS.index("peak_power_defect")].max()<1.e-8


def advance(w,graph,out,n):
    tape=torch.empty((n,w.N,len(METRICS)),device=w.m.device,dtype=torch.float64)
    tail=[]
    for i in range(n):
        graph.replay()
        tape[i].copy_(out)
        if i>=n-500:
            tail.append(torch.cat((w.x[:,:w.B],w.v[:,:w.B],w.forces[:,:w.B]),2))
    log=numpy(tape)
    check(w,log)
    return log,settle(w,tail,log)


def relax(app,src,folder):
    # Up to 100,000 steps. Check every 5000 from the preserved step-10,000 state.
    meta=read(folder/"glass1.json")
    data=load(folder/"glass1.npz")
    assert meta["end"]==10000 and data["modes"][0]=="release" and meta["cases"][0]["mode"]=="release"
    w=Glass(app,src,SINGLE)
    restore_first(w,data)
    assert abs(float(w.clock)*100.+START-10000)<1.e-4
    graph,out=capture(w)
    logs=[]
    records=[]
    current=10000
    status={k:v for k,v in meta["cases"][0].items() if k!="timeline"}
    last=status["settled"]
    while not last and current<100000:
        with timed("further_relaxation",1,start=current,length=5000):
            log,v=advance(w,graph,out,5000)
        current+=5000
        logs.append(log[:,0])
        status=v[0]
        last=status["settled"]
        records.append(dict(step=current,**status))
        print("REST",current,status,flush=True)
    # Independent no-load window. A one-off crossing is not sufficient.
    if last:
        with timed("unloaded_confirmation",1,start=current,length=1000):
            log,v=advance(w,graph,out,1000)
        current+=1000
        logs.append(log[:,0])
        status=v[0]
        last=status["settled"]
        records.append(dict(step=current,**status))
    case=RECEIPT/"relaxed.npz"
    save(case,dict(**w.state(),log=np.concatenate(logs) if logs else np.empty((0,len(METRICS))),
                   from_step=np.array(10000),step=np.array(current)))
    info=dict(baseline=sha(folder/"glass1.npz"),sha=sha(case),steps=current,settled=last,
              thresholds=THRESHOLDS,history=records)
    write(RECEIPT/"rest.json",info)
    return case,info


def reset_board(app,src,relaxed,info):
    if not info["settled"] or sha(relaxed)!=info["sha"]:
        raise RuntimeError("A settled and verified continuation is required")
    generated=load(relaxed)
    # Each board is evaluated both without intervention and with either of two prescribed strikes.
    modes=("aged","intact","damage_only","repair")
    variants=[(arm,h) for h in (0.,float(src["x"][0,245:,2].mean()),5.5) for arm in modes]
    w=Glass(app,src,tuple("release" if h==0. else "gravity" for arm,h in variants))
    m=w.m
    z={k:torch.as_tensor(generated[k][0],device=m.device) for k in STATE if k!="clock"}
    b=m.bound
    rim=m.b<b
    # An identical fresh stone in each treatment. A repaired state can have elastic pre-strain.
    for i,(arm,h) in enumerate(variants):
        w.x[i]=w.anchor[i]
        w.v[i].zero_()
        if h:
            w.x[i,b:,2]+=h-w.x[i,b:,2].mean()
        if arm in ("aged","repair"):
            w.x[i,:b]=z["x"][:b]
            w.v[i,:b]=z["v"][:b]
        w.live[i].fill_(True)
        w.first[i].zero_()
        if arm in ("aged","damage_only"):
            w.live[i,rim]=z["live"][rim]
            w.first[i,rim]=z["first"][rim]
    a,_,_,_=w.public(m,w.x,w.v,w.live)
    w.history.copy_(a[:,:,None].expand(-1,-1,4,-1))
    w.last_k.copy_(w.net.response(w.mat,w.history.float())[0])
    for i,(arm,h) in enumerate(variants):
        if arm=="aged":
            w.history[i,rim]=z["history"][rim]
            w.last_k[i,rim]=z["last_k"][rim]
            assert torch.equal(w.x[i,:b],z["x"][:b]) and torch.equal(w.v[i,:b],z["v"][:b])
            assert torch.equal(w.first[i,rim],z["first"][rim])
    old=w.live.clone()
    old_count=(~old&rim).sum(1)
    init=numpy(w.storage())
    assert torch.equal(w.x[1,:b],w.x[2,:b]) and torch.equal(w.v[1,:b],w.v[2,:b])
    for i in range(0,len(variants),4):
        assert all(torch.equal(w.x[i,b:],w.x[i+j,b:]) for j in range(4))
    graph,out=capture(w)
    samples=[w.x.clone()]
    tape=[]
    with timed("identical_second_input",len(variants),steps=600):
        for i in range(600):
            graph.replay()
            samples.append(w.x.clone())
            tape.append(out.clone())
    log=numpy(torch.stack(tape))
    check(w,log)
    assert not (w.live&~old).any()
    pictures=numpy(torch.stack(samples))
    ext=(~m.mask[m.a])&(~m.mask[m.b])&rim
    records=[]
    for j,(arm,h) in enumerate(variants):
        contact=log[:,j,METRICS.index("contact")]
        if not h:
            assert not contact.any()
        touch=np.flatnonzero(contact>0.)
        response=pictures[:,j,:b]-pictures[:,j%4,:b]
        center=response[:,m.bound//2]
        damage=(~w.live[j])&old[j]&rim
        records.append(dict(arm=arm,height=h,old=int(old_count[j]),initial_energy=float(init[j]),
            new=int(damage.sum()),new_outer=int((damage&ext).sum()),
            new420=int(log[419,j,METRICS.index("breaks")]-int(old_count[j])),
            onset=int(touch[0]+1) if len(touch) else None,impulse=float(contact.sum()),
            center_down=float(-center[:,2].min()),peak_displacement=float(np.linalg.norm(response,axis=-1).max())))
    write(RECEIPT/"second.json",dict(origin=info["sha"],step=info["steps"],conditions=records))
    save(RECEIPT/"second.npz",dict(x=pictures,log=log,first=w.first,prior=old,names=np.array(METRICS),
         a=m.a,b=m.b,core=m.mask))
    for row in records:
        print("SECOND",row,flush=True)


@torch.no_grad()
def main():
    app=runtime()
    src=source()
    saved,info=relax(app,src,ROOT/"records/unload_long")
    if info["settled"]:
        reset_board(app,src,saved,info)
    else:
        print("NO AT-REST CLAIM",info["history"][-1],flush=True)


if __name__=="__main__":
    main()
