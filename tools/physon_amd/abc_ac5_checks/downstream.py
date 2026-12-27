"""Independent cold control, restricted measurement, and fixed-span grid audit."""
import torch,numpy as np
import torch.nn.functional as F
from trial import W,RECORD,S,SEEDS,lock,locked,digest,read,now,save_rows,TRANSFER_LOCK,PREFIX,SPLIT
from analysis_shared import details
from world import (runtime,domain,energy,start,exchange,missing,fork,equal,restore,impulse,forcing,
                   state_bytes,frozen)
from materials import specimens,field,regime,survey
from apparatus import specimen_group
from branches import camera_feedback,repeat,precise,response
from scene import summarize,register,exposure
from evidence import observe_after,prestate,prob
from goals import objective,queries,G
from planner import load_plan
from handoff import check,reader
from choice import risk,combine,curve,decide

MAIN=W.parents[1]/"records"
PRIMARY="70efdeaebfbfa1b5cd6cacbd5f67d2e048ae8c31c34308fdd9762ee09a430e52"
H=32


def setup():
    assert digest(MAIN/"lock.json")==PRIMARY
    cfg=read(MAIN/"lock.json")
    assert cfg["prior"]["transfer_lock"]==TRANSFER_LOCK
    for name in ("a-receipt.json","c-receipt.json"):
        raw=(MAIN/name).read_bytes()
        with (RECORD/name).open("xb") as f:f.write(raw)
    for key in ("a","c"):check(key)
    for f in (W/"src").glob("*.py"):
        if f.name!="downstream.py":assert digest(f)==cfg["program"]["src/"+f.name]
    print(lock({},dict(parent=PRIMARY,panels=["novel","mesh"],rng=101206725,bootstrap=50000)))


def stats_to_rows(q,seed,offset):
    data=torch.stack([x.float() for x in q.values()],1)
    assert data.isfinite().all()
    return [dict(case=offset+j//2,variant=j%2,seed=seed,**dict(zip(q,z))) for j,z in enumerate(data.tolist())]


def drives(m,p):
    a=lambda k:forcing(m,p,k)
    return torch.stack([.87*a("strike")+.53*a("twist"),-.85*a("bend")+.52*a("shear"),
                        .91*a("oblique")+.45*a("cycle")],1)


def act80(w,t):
    q=precise(fork(w,t.size(1)))
    impulse(q,t.flatten(0,1));q.advance(80);energy(w.m,q)
    return q


def end(q,t,code):
    gain=t.new_tensor([0.,-.67,.68])[code]
    impulse(q,t*gain[:,None,None]);q.advance(96)
    # A previously unseen, partial transverse unloading.
    impulse(q,-.27*t)
    q.advance(160);energy(q.m,q)
    return q


def full(w,p,t):
    n=len(t)
    q=act80(w,t)
    mid=q.x.view(n,3,-1,3).float()
    early=response(q,repeat(p,3)).view(n,3,-1)
    r=end(fork(q,3),t.flatten(0,1).repeat_interleave(3,0),torch.arange(3,device=t.device).repeat(n*3))
    y=response(r,repeat(p,9)).view(n,9,-1).float()
    return dict(y=y,pre=early.float(),signal=mid,x=r.x.view(n,9,-1,3),v=r.v.view(n,9,-1,3),
                fail=(r.first<=160).view(n,9,-1),power=max(energy(w.m,r),energy(w.m,q)),terminal=r)


def state(p,z,w,roll,reading):
    root=response(w,p)
    return dict(**summarize(w.m,p,z,root[:,10],root[:,:13],root[:,14:],reading),pre=roll["pre"],y=roll["y"])


def visible(m,rig,p,packet,signal):
    return camera_feedback(m,rig,p,None,signal.contiguous(),packet)


def replay(net,p,z,states,forecast,observations,recipe,pr):
    costs=[]
    for w,y,images in zip(states,forecast,observations):
        data=curve(net,state(p,z,w,y,images))
        costs.append(combine(data,recipe["mix"],recipe["feedback"]))
    return risk(*costs,pr,recipe["robust"])


def example(w,z,i=0):
    # Real frames sampled from the actual unwarped 3-D integration, no interpolation of dynamics.
    return dict(x=torch.stack([w.frames[j][0][i] for j in range(0,161,4)]).float().tolist(),
                onset=w.first[i].int().tolist(),energy=[float(w.frames[j][2][i]) for j in range(0,161,4)])


def novel(seed,offset,example_needed):
    api=runtime(seed)
    opened,active,secret=specimen_group(api,"novel",offset,H)
    m,rig,p,height,pictures=active
    engine,net,z,x=register(seed,opened,active)
    base=load_plan(seed,check("a")["weights"])
    infer,cal=reader(seed)
    recipe=read(MAIN/"lock.json")["settings"]
    states=prestate(m,p,z,net,height)
    evidence=observe_after(m,rig,p,z,*states,pictures,height,(x[...,3]>0.).float().mean((1,2,3)))
    weak=prob(infer,evidence,cal["temperature"])
    motions=drives(m,p)
    # Freeze/resume both histories, then form every predicted branch before calling the real actuator.
    restored=[restore(w,state_bytes(w)) for w in states]
    assert all(equal(a,b) for a,b in zip(restored,states))
    forecast=[full(w,p,motions) for w in restored]
    empty=[motions.new_zeros(len(height),3,13) for _ in states]
    initial=replay(base,p,z,restored,forecast,empty,recipe,weak)
    rows=torch.arange(len(height),device=m.device)
    goal=(offset+rows//2)%G
    first=decide(initial,0)[rows,goal]//3
    step=motions[rows,first]
    truth,physical=secret
    ongoing=act80(physical,step[:,None])
    packet=exposure(rig,ongoing.x.float()[:,None],"novel",offset)[0]
    readings=[]
    for v in forecast:
        observed=visible(m,rig,p,packet,v["signal"][rows,first])
        h=torch.zeros_like(empty[0]);h[rows,first]=observed;readings.append(h)
    updates=replay(base,p,z,restored,forecast,readings,recipe,weak)
    assert torch.equal(updates[:,:,0],initial[:,:,0])
    choice=decide(updates)[rows,goal]
    assert torch.equal(choice//3,first)
    final=end(ongoing,step,choice%3)
    chosen=response(final,p).float()
    # The real candidate table and unchosen images only exist after the completed decision.
    ref=full(physical,p,motions)
    pictures=exposure(rig,ref["signal"],"novel",offset)
    for v,signals in zip(forecast,readings):
        all_feedback=torch.stack([visible(m,rig,p,im,v["signal"][:,i]) for i,im in enumerate(pictures)],1)
        assert torch.equal(all_feedback[rows,first],signals[rows,first])
        signals.copy_(all_feedback)
    alternate=replay(base,p,z,restored,forecast,readings,recipe,weak)
    actions=decide(alternate)
    assert torch.equal(choice,actions[rows,goal])
    err=float((chosen-ref["y"][rows,choice]).abs().max())
    assert err<1.e-5,err
    cost=objective(ref["y"],queries(m.device))["total"]
    q=dict(total=cost[rows,goal,choice],best=cost[rows,goal].amin(1),start=cost[rows,goal,decide(initial,0)[rows,goal]],
           allcost=cost.gather(2,actions[...,None]).squeeze(2).mean(1),read_change=(choice!=decide(initial,0)[rows,goal]).float())
    peak=max(energy(m,final),ref["power"],*[v["power"] for v in forecast])
    for key,estimate in (("point",z),("prior",missing(api,m,p)),("swap",exchange(z))):
        candidate=start(m,p,estimate,net,None,height)
        out=full(candidate,p,motions)
        peak=max(peak,out["power"])
        for name in ("x","v"):
            q[key+"_"+name]=(out[name][:,:,:m.bound]-ref[name][:,:,:m.bound]).norm(dim=-1).mean((1,2))
        q[key+"_link"]=(out["fail"]!=ref["fail"]).float().mean((1,2))
        q[key+"_cost"]=cost.gather(2,objective(out["y"],queries(m.device))["total"].argmin(2)[...,None]).mean((1,2))
        del out
    demo={}
    if example_needed:
        # Fixed unselected case IDs are included to let readers inspect the branching of a single root.
        demo=dict(target=m.bound,edges=torch.stack([m.a,m.b],1).tolist(),weak=float(weak[0]),goal=int(goal[0]),
                  choice=int(choice[0]),observed=example(final,z),real=[example(ref["terminal"],z,i) for i in range(9)],
                  worlds=[[example(v["terminal"],z,i) for i in range(9)] for v in forecast],cost=cost[0].tolist())
    return stats_to_rows(q,seed,offset),dict(physics=peak,delta=err,serial=len(height),demo=demo)


def mesh(seed,offset):
    api=runtime(seed);net=api.parent.parent.network(10)
    from matter16 import lab,specimen
    results={};measure={};peak=0.
    for split,side,steps in (("fine",6,120),("mesh",7,144)):
        m,rig,_=domain(api,split)
        assert m.shape==(side,)*3
        p,d=specimens(m,"mesh",offset,H)
        p["shell"][:,m.faces]=0
        d["gap"].zero_()
        # The generator draws its level after a variable-length edge vector. Use the
        # same independent binary realization across the two resolutions.
        if side==7:d["level"]=results[6][2].clone()
        scale=5./(side-1)
        signals=survey(m,rig,p,d,"mesh",offset)
        z,_=frozen(api,m,rig,p,signals)
        b,z0=m.bound,m.ref[:m.bound]
        u=torch.zeros_like(p["v"])
        u[:,:b,1]=.39*torch.cos(z0[:,0]*torch.pi*2./(side-1))
        u[:,:b,1]-=u[:,:b,1].mean(1,keepdim=True)
        control=dict(p,v=lab(u,m.axes(p)))
        storage={}
        from world import strength
        for key,h,t,simulator in (("true",field(d),regime(d),None),("pred",z,None,net)):
            w=strength(m,m.world(control,simulator,h["material"],h["absent"]),t)
            w.advance(steps);peak=max(peak,energy(m,w))
            dx=specimen(w.x[:,:b]-p["x"][:,:b],m.axes(p))*scale
            dv=specimen(w.v[:,:b],m.axes(p))
            storage[key]=(dx,dv)
            measure[key+str(side)+"_broken"]=((w.first>0)&(w.first<=steps)).float().mean(1)
        for k in (0,1):
            measure[("x" if k==0 else "v")+str(side)]=(storage["pred"][k]-storage["true"][k]).norm(dim=2).mean(1)
        results[side]=(storage,p["materials"],d["level"])
    assert torch.equal(results[6][1],results[7][1]) and torch.equal(results[6][2],results[7][2])
    for key in ("true","pred"):
        for j,tag in enumerate(("x","v")):
            target=results[6][0][key][j]
            fine=results[7][0][key][j]
            x=fine.view(len(fine),7,7,7,3).permute(0,4,1,2,3)
            y=F.interpolate(x,size=(6,6,6),mode="trilinear",align_corners=True).permute(0,2,3,4,1).reshape_as(target)
            measure[key+"_step_"+tag]=(target-y).norm(dim=2).mean(1)
    return stats_to_rows(measure,seed,offset),dict(physics=peak)


@torch.no_grad()
def execute(arm,seed,graph):
    cfg=locked()
    assert digest(MAIN/"lock.json")==PRIMARY
    tic=now();rows=[];checks=[]
    for offset in (0,32):
        data,h=novel(seed,offset,seed==101 and offset==0) if arm=="novel" else mesh(seed,offset)
        rows.extend(data);checks.append(h)
    return dict(**save_rows(arm+"_"+str(seed),rows),test=arm,checks=checks,physics=max(t["physics"] for t in checks),
                work_units=len(rows),wall_s=now()-tic)


if __name__=="__main__":setup()
