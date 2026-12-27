import math
import torch
from plate import DURATION,DEFAULT,TOL


def lookup(table,peak):
    # Linear interpolation on a tabulated response. All values arise from the deployed model.
    idx=(peak/.02).clamp(0.,8.)
    a=idx.floor().long().clamp_max(7)
    w=(idx-a)[...,None]
    ii=a[...,None,None].expand(-1,-1,1,2)
    left=table.gather(2,ii).squeeze(2)
    right=table.gather(2,ii+1).squeeze(2)
    y=left+(right-left)*w
    return y.unbind(2)


@torch.no_grad()
def probe(m,view,params,steps=DEFAULT,*,reference=False):
    """A symmetric displacement-controlled tensile probe. Integrate until fixed censor time."""
    dt=DURATION/steps
    n=len(view["live"])
    x=m.ref[None].expand(n,-1,-1)
    v=torch.zeros_like(x)
    live=view["live"]
    assert set(view)=={"live","r","control","force","probe"}
    if reference:
        import teacher
        q=params["q"]
    else:
        assert set(params)=={"table"}
        q=torch.zeros_like(view["r"][:,0])
    first=torch.where(live,steps+1,0).int()
    old=torch.zeros_like(q)
    force_curve=[];pos=[];vel=[];curve=[]
    phase=torch.arange(0,steps+1,device=m.device).float()/steps
    strain=view["probe"][:,None]*(.5-.5*torch.cos(math.pi*phase[None]))
    faults=torch.zeros(3,device=m.device,dtype=torch.int64)
    res=x.new_zeros(3)
    orig=live
    for j in range(steps):
        st,u=m.geometry(x)
        now=st.clamp_min(0.)
        if reference:
            fresh=torch.where(live,teacher.step(params,q,old,now,dt),q)
            k,limit=teacher.properties(params,fresh)
        else:
            fresh=torch.maximum(q,now)
            k,limit=lookup(params["table"],fresh)
        pair=(k*st*live)[...,None]*u
        inner=m.scatter(pair)
        force_curve.append(-inner[:,m.top,1].sum(1))
        free=(v+dt*inner)*(1.-.32*dt)
        bound=m.ref+strain[:,j+1,None,None]*m.axis
        vn=torch.where(m.anchors,(bound-x)/dt,free)
        constraint=(vn-free)*m.anchors
        residual=(vn-v+(.32*dt)*(v+dt*inner)-constraint).sum(1).norm(dim=1)
        norm=inner.norm(dim=-1).sum(1)
        net=inner.sum(1).norm(dim=1)/norm.clamp_min(1e-10)
        tau=(x[...,0]*inner[...,1]-x[...,1]*inner[...,0]).sum(1).abs()
        torque=tau/(x.norm(dim=-1)*inner.norm(dim=-1)).sum(1).clamp_min(1e-10)
        momentum=residual/(v.norm(dim=-1).sum(1)+vn.norm(dim=-1).sum(1)+dt*norm).clamp_min(1e-10)
        res=torch.maximum(res,torch.stack((net,torque,momentum)).amax(1))
        gone=live&(st>limit)
        first=torch.where(gone,j+1,first)
        faults[0]+=((~live)&pair.ne(0).any(-1)).sum()
        faults[1]+=(fresh<q).sum()
        live=live&~gone
        faults[2]+=(live!=(first>j+1)).sum()
        q,old=fresh,now
        x=torch.where(m.anchors,bound,x+dt*vn)
        v=vn
        if (j+1)%(steps//16)==0:
            pos.append(x);vel.append(v);curve.append((orig&~live).sum(1))
    first_event=torch.where(orig,first,steps+1).amin(1)
    idx=torch.as_tensor([steps//8,steps//4],device=m.device)
    force=torch.stack(force_curve,1)
    slope=(force[:,idx[1]]-force[:,idx[0]])/(strain[:,idx[1]]-strain[:,idx[0]]).clamp_min(1e-7)
    xy=torch.stack(pos,1)
    assert torch.isfinite(xy).all() and torch.isfinite(force).all() and not faults.any()
    assert float(res.max())<=TOL,res.tolist()
    return dict(first=first,hit=first_event,alive=live,count=torch.stack(curve,1),force=force,
                x=xy,v=torch.stack(vel,1),slope=slope,residual=res,violations=faults)
