"""Trace both numerical and semantic permutation risks on non-evaluation objects."""
import torch
from env24 import runtime

@torch.no_grad()
def examine(device):
    app=runtime(101,device)
    from world24 import pairs,endpoint_pair,move_mass,relabel,coefficients
    from families24 import public_and_hidden
    from common import SHAPES
    m=app.app.primary.domain(SHAPES[0])[0]
    for mode in ("base","cross","tie","trio","quad","five"):
        p,z,perm,_=public_and_hidden(m,"development",mode,2049,32)
        q=relabel(p,perm)
        s=move_mass(z["prob"],perm)
        n,k=p["materials"].shape[:2]
        ind=torch.arange(n,device=m.device)
        def old(u):
            a,b=torch.triu_indices(k,k,device=m.device)
            pair=torch.stack((u[:,a],u[:,b]),2).flatten(0,1)
            v=app.physics.encode(pair)[:,1].view(n,-1,5)
            result=v.new_zeros(n,k,k,5)
            result[:,a,b]=v
            result[:,b,a]=v
            return result
        def diffs(f):
            a,b=f(p["materials"]),f(q["materials"])
            d=(a[ind[:,None,None],perm[:,:,None],perm[:,None,:]]-b).abs().amax((0,1,2))
            u=coefficients(m,p,z["prob"],a)
            v=coefficients(m,q,s,b)
            return d.tolist(),[float((i-j).abs().max()) for i,j in zip(u,v)]
        cur=lambda z:pairs(z,app.physics)
        print("AUDIT",mode,"previous",diffs(old),"grouped",diffs(cur),"old-vs-new",
              (old(p["materials"])-cur(p["materials"])).abs().amax((0,1,2)).tolist(),flush=True)


if __name__=="__main__":
    examine("cpu")
