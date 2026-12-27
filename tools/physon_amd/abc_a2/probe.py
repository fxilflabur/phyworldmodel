"""Single card preflight, matched full trajectories and timed batch sizes."""
import torch
import mechanics as M
from trial import prior,profile,checkout,STEPS,now
from fast import accelerate,fingerprints
import commands

@torch.no_grad()
def run(seed):
    m=M.mesh()
    net,limits=prior(m,seed)
    fast=accelerate(net)
    trials=[]
    parity=[]
    for size in (16,32,64):
        panels=[]
        for i in range(4):
            at=STEPS[i%2]
            t=now()
            obs,u,c,p,truth,r=M.make(m,"bench",64*i,size,at)
            h=commands.compose(m,c,p,at,True,False,True,"bench")
            panels.append((at,obs,u,c,h,truth,r))
        def forecast(j,model,checkpoint=()):
            at,v,u,c,h,truth,r=panels[j]
            return M.rollout(m,c,h,M.observe(m,model,v,u,at),model,limits[at],checkpoint=checkpoint)
        trials.append(dict(method="standard",**profile(lambda i:forecast(i,net),size,size,1,3)))
        print(trials[-1],flush=True)
        if size==64:
            for j in (0,1):
                at,v,u,c,h,truth,r=panels[j]
                reference=M.advance_ref(m,c,r,truth,128,h)
                y=forecast(j,net)
                M.equal(y,forecast(j,fast,checkpoint=(12,47,65,87)),("x","v","first","damage","haz"))
                audit=M.rollout(m,c,h,dict(M.observe(m,net,v,u,at),v=r["v"]),net,limits[at],
                                schedule=reference["first"],oracle_k=truth["k"])
                M.equal(audit,reference)
                parity.append(dict(at=at,exact=True,resumed=True,reference=True))
                del y,audit,reference
            trials.append(dict(method="fast",**profile(lambda i:forecast(i,fast),size,size,1,3)))
            print(trials[-1],flush=True)
        del panels
    return dict(verified=parity,trials=trials,prior=checkout(),acceleration=fingerprints(),work_units=4*(16+32+64+64)+2*64*4,
                enabled=trials[-1]["rate"]>1.03*trials[-2]["rate"])
