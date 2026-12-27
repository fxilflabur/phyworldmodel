"""B4 frozen B3 event ledger and counterfactual factorization. No fitting and no hidden inputs in the baseline."""
import copy,torch
from torch import nn
from trial import prior, W, SEEDS, RECORD, digest, inherited, profile, now, locked, save_rows, STEPS
from fast import accelerate, fingerprints
import mechanics as M
from parent import EXPECTED
from ledger import Work,event_scores,region

PANELS=[("test",0),("test",64),("test",128),("test",192),("place",0),("place",64),("low",0)]

class Dual(nn.Module):
    def __init__(self,k,e):
        super().__init__()
        self.k=k
        self.e=e

    def forward(self,*args):
        a=self.k(*args)
        b=self.e(*args)
        return torch.cat((a[...,:1],b[...,1:]),-1)



def network(base,seed,fast=True):
    def build(head,mix):
        net=copy.deepcopy(base)
        path=W.parents[1]/"inherited"/f"{head}_{seed}.pt"
        assert digest(path)==EXPECTED[path.name]
        state=torch.load(path,weights_only=True,map_location="cuda")["state"]
        own=net.bonds.state_dict()
        assert own.keys()==state.keys()
        net.bonds.load_state_dict({k:torch.lerp(v,state[k],mix) for k,v in own.items()})
        return accelerate(net) if fast else net
    net=build("k",.50)
    net.bonds=Dual(net.bonds,build("e",.25).bonds)
    return net.eval().requires_grad_(False)


def reference_forces(m,ref,t,rate):
    # This scoring cache is shared by all five predictions. No model receives it.
    f=[]
    ref_imp=torch.zeros_like(ref["x"][:,0])
    for j in range(128):
        st,u=m.geometry(ref["x"][:,j])
        live=ref["first"]>j+rate
        true=m.scatter((st*t["k"]*live)[...,None]*u)
        if j%4==3:f.append(true)
        ref_imp+=.03*true
    return torch.stack(f,1),ref_imp


class Trace(Work):
    def __init__(self,m,ref,at):
        super().__init__(m,ref,at)
        self.force=[];self.imp=None

    def __call__(self,j,x,v,force,ext,nxt,st,k,live,broken):
        super().__call__(j,x,v,force,ext,nxt,st,k,live,broken)
        if j%4==3:self.force.append(force)
        self.imp=force*.03 if self.imp is None else self.imp+force*.03


def align(cache,record,loc):
    _,valid,near=loc
    target,ref_imp=cache
    err=torch.stack(record.force,1)-target
    area=near&valid[:,None]
    num=area.sum(1).clamp_min(1.)
    signal=err.norm(dim=-1).mean(1)
    return dict(force=signal.mean(1),near_force=(signal*area).sum(1)/num,
                internal_impulse=(record.imp-ref_imp).norm(dim=-1).mean(1),
                near_internal=((record.imp-ref_imp).norm(dim=-1)*area).sum(1)/num)




def schedules(a,b,at):
    # A fixed prediction for all interventions. Past events must already agree.
    initial=(a<=at)|(b<=at)
    assert torch.equal(a[initial],b[initial])
    p=(a>at)&(a<=at+128)
    q=(b>at)&(b<=at+128)
    masks=(p&q,p.logical_not()&q,p&q.logical_not())
    table={}
    for bits in range(8):
        v=a
        for j,mask in enumerate(masks):
            if bits&(1<<j):v=torch.where(mask,b,v)
        table[bits]=v
    assert torch.equal(table[7],b) and torch.equal(table[0],a)
    assert not ((masks[0]&masks[1])|(masks[1]&masks[2])|(masks[0]&masks[2])).any()
    return table


def score(m,ref,at,y,cache,log,loc,first0):
    q=M.metrics(y,ref,first0)
    q.update(log.values(y))
    q.update(align(cache,log,loc))
    detail=event_scores(m,y,ref,loc)
    for k,v in detail.items():
        if k in ("has_event","near_count","anchor") or k.startswith(("near4_","near16_","far16_")):
            q[k]=v
    truth,est=ref["first"],y["first"]
    hit=(truth>at)&(truth<=at+128)&(est>at)&(est<=at+128)
    lag=(est.int()-truth.int())*hit
    q.update(late=(lag>0).sum(1),early=(lag<0).sum(1),time_abs=lag.abs().sum(1),time_signed=lag.sum(1))
    return q


@torch.no_grad()
def panel(seed,split,offset,origins,dev=False):
    m=M.mesh()
    base,limits=prior(m,seed)
    assert inherited()==EXPECTED
    net=network(base,seed)
    t=now();timing=[];rows=[];physical=[];calls=0
    ft=accelerate(base)
    for at in origins:
        obs,u,c,p,truth,r=M.make(m,split,offset,64,at)
        h=M.drive(m,c,p,at)
        ref=M.advance_ref(m,c,r,truth,128,h)
        loc=region(m,ref,at)
        cache=reference_forces(m,ref,truth,at)
        z=M.observe(m,net,obs,u,at)
        native=M.rollout(m,c,h,z,net,limits[at])
        times=schedules(native["first"],ref["first"],at)
        # True K and the true schedule with the actual initial speed must reproduce the independent solver.
        control=M.rollout(m,c,h,dict(z,v=r["v"]),net,limits[at],schedule=times[7],oracle_k=truth["k"])
        M.equal(control,ref)
        del control
        def report(name,model,state,schedule,oracle):
            tick=now()
            trace=Trace(m,ref,at)
            y=M.rollout(m,c,h,state,model,limits[at],monitor=trace,schedule=schedule,oracle_k=oracle)
            dt=now()-tick
            if schedule is not None:assert torch.equal(y["first"],schedule)
            if name=="d00":M.equal(y,native,("x","v","first","damage","haz"))
            values=score(m,ref,at,y,cache,trace,loc,obs["first"])
            physical.append(float(y["residual"].max()))
            timing.append(dict(arm=name,origin=at//4,rollout_s=dt,score_s=now()-tick-dt))
            return values
        # Only deduplicate whole-batch identical schedules, never duplicate inputs to fill a batch.
        schedules_cpu=torch.stack(list(times.values())).cpu()
        groups=[next(i for i in range(b+1) if torch.equal(schedules_cpu[b],schedules_cpu[i])) for b in range(8)]
        for bit in (0,8):
            scores={}
            for j in range(8):
                name=f"d{bit+j:02}"
                if groups[j]==j:
                    scores[j]=report(name,net,z,times[j],truth["k"] if bit else None)
                    calls+=1
                rows.extend(M.export(scores[groups[j]],arm=name,seed=seed,split=split,offset=offset,origin=at//4))
            del scores
        orig=report("ft2",ft,M.observe(m,ft,obs,u,at),None,None)
        rows.extend(M.export(orig,arm="ft2",seed=seed,split=split,offset=offset,origin=at//4))
        print(split,offset,at,seed,calls,round(now()-t,3),flush=True)
        del native,z,ref,cache
    tag=("dev" if dev else "confirm")+f"_{seed}_{split}_{offset}"
    return dict(**save_rows(tag,rows),physics=max(physical),verified=True,violations=0,wall_s=now()-t,
                origins=list(origins),work_units=(calls+3*len(origins))*64,explicit=calls,
                timing=timing,scored=len(rows),reference_units=64*len(origins))


@torch.no_grad()
def benchmark(seed):
    assert inherited()==EXPECTED
    m=M.mesh()
    base,limits=prior(m,seed)
    full=network(base,seed,False)
    fast=network(base,seed,True)
    trials=[]
    for bs in (16,32,64):
        examples=[]
        for i in range(4):
            at=STEPS[i%2]
            obs,u,c,p,t,r=M.make(m,"bench",i*64,bs,at)
            h=M.drive(m,c,p,at)
            examples.append((at,obs,u,c,h))
        def one(i,net):
            at,o,u,c,h=examples[i]
            return M.rollout(m,c,h,M.observe(m,net,o,u,at),net,limits[at])
        trials.append(dict(label="native",**profile(lambda i:one(i,full),bs,bs,1,3)))
        if bs==64:
            for i in (0,1):M.equal(one(i,full),one(i,fast),("x","v","first","damage","haz"))
            trials.append(dict(label="fast",**profile(lambda i:one(i,fast),bs,bs,1,3)))
        print(trials[-1],flush=True)
    return dict(trials=trials,verified=True,accelerator=fingerprints(),work_units=sum(v["valid_cases"] for v in trials))


def run(job):
    cfg=locked()
    assert cfg["accelerator"]==fingerprints()
    return panel(SEEDS[job//len(PANELS)],*PANELS[job%len(PANELS)],STEPS)
