"""Unchanged FT2 and B3 Transformer and reference-only force diagnostics."""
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
