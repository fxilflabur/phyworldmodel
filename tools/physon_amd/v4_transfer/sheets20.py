"""Synthetic sheets in a disjoint material namespace. Never used as an inference dependency."""
import torch
import numpy as np
from parents20 import C
from datax import Reference,check_answer,schedule
from inputs7 import materials
SPLITS=("fit","dev","cal","main","low","stress","demo")
SIZES=(1536,128,128,512,64,256,64)
IDS=(3810000,3820000,3830000,3840000,3850000,3860000,3870000)
DATA2=2026194200


def sheet(group,i,part=None):
    j=SPLITS.index(group)
    config=schedule(DATA2+j,SIZES[j])
    noisy=group=='stress' or (group=='fit' and i//64%3==2) or (group in ('cal','dev') and i//64%2==1)
    if group=='low':
        config["strain_rates"]=np.random.default_rng(DATA2+87).uniform(.018,.030,64).astype(np.float32)
    sigma=(.35 if group=='stress' else .32) if noisy else .25
    m=C.Mesh()
    sim=Reference(m)
    pieces=[]
    for start in range(i,i+64,16):
        params={k:v[start:start+16] for k,v in config.items()}
        ids=IDS[j]+np.arange(start,start+16)
        d=sim.simulate_batch(ids,hetero=sigma,**params)
        mat=materials(ids,params,sigma)
        check_answer(m,d,dict(k=mat[...,0],crit=mat[...,1]))
        assert torch.equal(torch.einsum("nj,bkj->bnk",m.ref,d["A"]),d["axis"])
        val={k:d[k].cpu().clone() for k in ("A","axis","rate","ramp")}
        val.update(true_k=mat[...,0].contiguous().cpu(),x=d["x"][:,::4].contiguous().cpu(),v=d["v"][:,::4].contiguous().cpu(),first=d["first"].cpu(),
                   mode=torch.tensor(params["load_modes"]))
        pieces.append(val)
    ans={k:torch.cat([q[k] for q in pieces]).cuda() for k in pieces[0]}
    noise=np.empty((64,4,C.N,2),np.float32)
    seen=np.empty((64,4,C.N),bool)
    probe=np.empty((64,4,C.E),bool)
    for k in range(64):
        rng=np.random.default_rng([DATA2+120+j,i+k])
        seen[k]=rng.random((4,C.N))<(.4 if noisy else .6)
        noise[k]=rng.normal(0.,.0016 if noisy else .0008,(4,C.N,2))
        probe[k]=rng.random((4,C.E))<.5
    ans.update(noise=torch.as_tensor(noise,device="cuda"),seen=torch.as_tensor(seen,device="cuda"),
               probe=torch.as_tensor(probe,device="cuda"))
    return ans
