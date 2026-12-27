"""No training or retuning. A second, independent same-state crossover."""
import torch
from fast import accelerate,fingerprints
from trial import W,SEEDS,STEPS,prior,lock,locked,inherited,RECORD,read,save_rows,now
from parent import EXPECTED
import mechanics as M

PANELS=(("test",0),("test",64),("test",128),("test",192),("low",0))


class Crossover:
    """Fused FT2 and B2 functions on the same observed and predicted tensors."""
    law="C"

    def __init__(self,k,e):
        self.k,self.e=k,e

    def encode_prefix(self,x,access):
        return self.k.encode_prefix(x,access),self.e.encode_prefix(x,access)

    def encode_frame(self,x,flags,access):
        return self.k.encode_frame(x,flags,access),self.e.encode_frame(x,flags,access)

    def transition(self,m,time,mat,initial,node,edge,active,root,access):
        a=self.k.transition(m,time[0],mat[0],initial,node,edge,active,root,access)
        b=self.e.transition(m,time[1],mat[1],initial,node,edge,active,root,access)
        return torch.cat((a[...,:1],b[...,1:]),-1)


def nets(m,seed):
    assert inherited()==EXPECTED
    a,limits=prior(m,seed)
    b,_=prior(m,seed)
    p=W.parents[1]/"inherited"/f"joint_{seed}.pt"
    b.load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["state"])
    a,b=accelerate(a),accelerate(b)
    return dict(v00=a,v10=Crossover(b,a),v01=Crossover(a,b),v11=b),limits


@torch.no_grad()
def pilot(seed):
    m=M.mesh()
    models,limits=nets(m,seed)
    trials=[]
    for at in STEPS:
        obs,u,c,p,truth,t=M.make(m,"bench",at,64,at)
        h=M.drive(m,c,p,at)
        for arm in ("v00","v11"):
            net=models[arm]
            def run(obj):
                z=M.observe(m,obj,obs,u,at)
                return M.rollout(m,c,h,z,obj,limits[at])
            run(net)
            start=now()
            single=run(net)
            normal=now()-start
            start=now()
            combined=run(Crossover(net,net))
            mixed=now()-start
            M.equal(single,combined,("x","v","haz","first","damage"))
            trials.append(dict(at=at,arm=arm,batch=64,original=normal,dual=mixed,exact=True))
    return dict(trials=trials,work_units=12*64,verified=True,violations=0)


@torch.no_grad()
def block(index):
    cfg=locked()
    assert cfg["fast"]==fingerprints()
    seed=SEEDS[index//5]
    split,offset=PANELS[index%5]
    m=M.mesh()
    models,limits=nets(m,seed)
    order=list(models)
    rows=[];timing=[];residual=[]
    start=now()
    for at in STEPS:
        obs,u,c,p,truth,r=M.make(m,split,offset,64,at)
        h=M.drive(m,c,p,at)
        ref=M.advance_ref(m,c,r,truth,128,h)
        shift=(at+index)%4
        for arm in order[shift:]+order[:shift]:
            net=models[arm]
            before=now()
            z=M.observe(m,net,obs,u,at)
            out=M.rollout(m,c,h,z,net,limits[at])
            elapsed=now()-before
            q=M.metrics(out,ref,obs["first"])
            rows.extend(M.export(q,offset=offset,split=split,arm=arm,seed=seed,origin=at//4))
            timing.append(dict(arm=arm,n=64,at=at,s=elapsed))
            residual.append(float(out["residual"].max()))
            del out,z
        print(index,at,seed,round(now()-start,2),flush=True)
    return dict(**save_rows("confirm_"+str(index),rows),work_units=len(rows),reference_units=128,
                timing=timing,elapsed=now()-start,violations=0,physics=max(residual))


def execute(arm,seed,graph):
    if arm=="pilot":return pilot(seed)
    if arm=="confirm":return block(seed)
    raise ValueError(arm)


if __name__=="__main__":
    assert inherited()==EXPECTED
    assert read(RECORD/"b-pilot/pilot_101.json")["result"]["verified"]
    print("LOCK",lock({},dict(fast=fingerprints(),panels=PANELS,batch=64,rng=55104007,bootstrap=50000)))
