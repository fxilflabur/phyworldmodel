"""Read-only loading of released parent networks and end-to-end batch parity."""
import copy
import torch
from torch import nn
from trial import prior, W, RECORD, S, digest, read, inherited, profile, now, LINE
from fast import accelerate, fingerprints
import mechanics as M
from parent import EXPECTED

ACTION=LINE=="a"
if ACTION:import commands


def old(base,seed):
    assert inherited()==EXPECTED
    net=copy.deepcopy(base)
    if ACTION:net.now=nn.Linear(17,32,device="cuda")
    path=W.parents[1]/"inherited"/f"joint_{seed}.pt"
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["state"])
    return net.eval().requires_grad_(False)


@torch.no_grad()
def bench(seed):
    m=M.mesh()
    base,limits=prior(m,seed)
    template=old(base,seed)
    accelerated=accelerate(template)
    samples=[];timing=[];tests=[]
    for batch in (16,32,64):
        samples.clear()
        for i in range(4):
            at=(76,128)[i%2]
            obs,u,c,p,t,r=M.make(m,"bench",64*i,batch,at)
            if ACTION:h=commands.compose(m,c,p,at,False,True,True,"bench")
            else:h=M.drive(m,c,p,at)
            samples.append((obs,u,c,h,at,r,t))
        def forecast(i,model):
            o,u,c,h,at,_,_=samples[i]
            z=M.observe(m,model,o,u,at)
            return M.rollout(m,c,h,z,model,limits[at],access="joint" if ACTION else "base")
        trial=profile(lambda i:forecast(i,template),batch,batch,1,3)
        timing.append(dict(method="native",**trial))
        if batch==64:
            for i in (0,1):
                o,u,c,h,at,r,t=samples[i]
                y=forecast(i,template);z=forecast(i,accelerated)
                M.equal(y,z,("x","v","first","damage","haz"))
                ref=M.advance_ref(m,c,r,t,128,h)
                audit=M.rollout(m,c,h,dict(M.observe(m,base,o,u,at),v=r["v"]),base,limits[at],
                                oracle_k=t["k"],schedule=ref["first"])
                M.equal(ref,audit)
                tests.append(dict(at=at,exact=True,oracle=True))
                del y,z,audit,ref
            timing.append(dict(method="fast",**profile(lambda i:forecast(i,accelerated),64,64,1,3)))
        print(timing[-1],flush=True)
    return dict(verified=tests,trials=timing,accelerator=fingerprints(),work_units=4*(16+32+64+64)+2*64*4,
                enabled=timing[-1]["rate"]>1.03*timing[-2]["rate"])
