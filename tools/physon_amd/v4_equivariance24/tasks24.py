"""Disjoint operations. The evaluation driver is loaded only when requested."""
import sys,time
import torch
from env24 import runtime,clock,ROOT,write,save,sha,numpy


@torch.no_grad()
def bench(item):
    app=runtime(101)
    from world24 import simulate,relabel,move_mass,observe,restore
    from families24 import acquire
    from signals24 import basis
    records=[]
    for j,(panel,n) in enumerate((("trio",4),("trio",8),("trio",16),("trio",32),("trio",64),("trio",64),
                                   ("trio",64),("base",32),("tie",32),("long",32),("five",16),("one",8))):
        t=clock()
        torch.cuda.reset_peak_memory_stats()
        m,rig,p,images,z,perm,res=acquire(app,"bench",panel,j*128,n)
        a=clock()
        x=observe(m,rig,p,app.physics,images,True)
        b=clock()
        features=basis(m,p,app.physics,x)
        c=clock()
        # The permuted non-deployment diagnostic uses an independently generated feasible hypothesis.
        g=torch.Generator(device=m.device).manual_seed(297501+j)
        prob=torch.rand(z["prob"].shape,device=m.device,generator=g)
        prob=(prob.double()/prob.double().sum(2,keepdim=True)).float()
        absent=torch.rand(z["absent"].shape,device=m.device,generator=g)<.05
        h=dict(prob=prob,absent=absent)
        y=simulate(m,p,app.physics,h,False,True)
        d=clock()
        after=restore(m,p,app.physics,h,y["state"])
        assert all(torch.equal(after[k],y[k][:,21:]) for k in ("x","v","energy"))
        assert torch.equal(after["first"],y["first"])
        q=relabel(p,perm)
        rotated=dict(prob=move_mass(prob,perm),absent=absent)
        permuted=simulate(m,q,app.physics,rotated)
        e=clock()
        row=dict(mode=panel,n=n*2,warmup=j==0,total=e-t,acquisition=a-t,nominal=b-a,adjoint=c-b,
                 physical=d-c,checks=e-d,rate=n*2/(e-t),observations=n*2/(c-t),peak=torch.cuda.max_memory_allocated()/1048576,
                 residual=max(float(y["residual"].max()),float(permuted["residual"].max()),float(res.max())),
                 motion=float((y["x"]-permuted["x"]).abs().max()),clock_errors=int((y["first"]!=permuted["first"]).sum()),
                 signal=round(float(x[...,:3].abs().mean()),7),sensitivity={k:float(v.abs().mean()) for k,v in features.items()})
        records.append(row)
        print("BENCH",row,flush=True)
        del y,after,permuted,x,features,images
    return dict(rows=records,summary=f"{len(records)} batches")


def run(item):
    op=item["op"]
    if op=="bench":
        return bench(item)
    if op in ("collect","data_test"):
        from collect24 import collect
        return collect(item)
    if op in ("timing","fit"):
        from train24 import train
        return train(item)
    if op in ("evaluate","calibrate","contract","freeze"):
        from study24 import execute
        return execute(item)
    raise ValueError(op)
