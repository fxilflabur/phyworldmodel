"""Causal diagnostics from observed pixels and the frozen predictive history.

Impact sensitivities hold the contact, the threshold schedule and the local tangent
fixed. They never replace forces in the physical simulation.
"""
import torch
from common import solid
from consistency20 import operators,forward_terms,adjoint
from memory22 import sequential
from writeback import inputs,TIMES
from matter16 import specimen


def posterior(app,shown,paired=True):
    m,rig,p,packets,g,cam,q,frames=shown
    u=app.primary
    base=solid(app)
    signal=u.mgmt.observe(m,rig,p,base,packets,paired)
    old=u.reader.estimate(m,u.model("B"),signal,p,app.policy["prior"],app.policy["decode"])
    old["uncertain"]=u.aux.supplemental(m,p,base,signal,old,u.model("E"))
    z=app.material.correct(m,p,base,signal,old,app.model("B"),app.policy["field"])
    est={k:z[k] for k in old}
    w=sequential(g,q,est,base)
    data=inputs(g,cam,q,est,w,frames)
    return est,w,data,signal


def node_work(m,p,base,est,ops,work):
    """Map a derivative w.r.t. relative spring strength into endpoint evidence."""
    a,b,unit,k=ops[:4]
    field=p["shell"].float().clone()
    field[:,m.core]=est["material"]
    u,v=field[:,a],field[:,b]
    stiffness=base.encode(p["materials"])[...,0]
    low=(stiffness[:,2]-stiffness[:,1])[:,None]
    high=(stiffness[:,1]-stiffness[:,0])[:,None]
    norm=(k*m.rest[:len(a)][None]).clamp_min(1.)
    total=work.new_zeros(len(work),m.bound,4,work.size(-1),5)
    for idx,l,r,direction in ((a,u,v,unit),(b,v,u,-unit)):
        slope=torch.where(l==r,.5*(low+high),torch.where(l>r,high,low))/norm
        h=work*slope[...,None,None]
        vec=h[...,None]*direction[None,:,None,None]
        total.index_add_(1,idx,torch.cat((h[...,None],h.abs()[...,None],vec),-1))
    return total[:,m.core].flatten(3).asinh().clamp(-8.,8.)


def low_load(m,p,base,est,signal):
    ref=operators(m,p,base,torch.full_like(est["material"],.5))
    nom=forward_terms(ref,torch.zeros_like(est["prob"]),m.edges,False)[0]
    ops=operators(m,p,base,est["material"])
    a,b=ops[:2]
    gap=ops[3].new_zeros(ops[3].shape)
    gap[:,m.edges]=est["absent"].float()
    ids=torch.arange(len(a),device=m.device)
    pred,weight,tape=forward_terms(ops,gap,ids)
    delta=signal.transpose(2,3)
    err=((pred-nom)[:,m.faces]-delta[...,:3])/.00085
    du=torch.zeros_like(pred)
    du[:,m.faces]=delta[...,3:]*err/(1.+err.square()).sqrt()/.00085
    slope=adjoint(ops,weight,tape,ids,du)
    h=node_work(m,p,base,est,ops,-slope*weight[...,None,None])
    force=torch.stack([tape[i-1][:,m.edges] for i in (20,44,68,96)],2)
    return h,torch.cat((slope[:,m.edges].asinh(),force*3.),-1).clamp(-8.,8.),ops


def impact(m,p,base,est,w,data,ops):
    """Four optical residuals, four adjoint channels on the predicted intact or cut mesh."""
    a,b,axis,k,vis,_=ops
    x=data["features"][:,:m.bound]
    # dx = imaged minus predicted displacement in specimen coordinates.
    diff=-x[...,:3]/(160.*.0012)
    grad=diff*x[...,3:4]/(1.+diff.square().sum(-1,keepdim=True)).sqrt()/.0012
    basis=m.axes(p)
    gx=torch.zeros_like(grad)
    gv=torch.zeros_like(grad)
    slope=x.new_zeros(len(x),len(a),4)
    magnitude=torch.zeros_like(slope)
    evidence=torch.zeros_like(slope)
    accumulated=torch.zeros_like(slope)
    rest=m.rest[:len(a)]
    for stop in range(80,0,-4):
        if stop in TIMES:
            j=TIMES.index(stop)
            gx[:,:,j]+=grad[:,:,j]
        start=stop-4
        loc,vel,_=w.frames[start]
        loc=specimen(loc,basis)
        vel=specimen(vel,basis)
        length,unit,speed=m.geometry(loc,vel,a,b)
        du=length-rest
        raw=k*du+vis*speed
        live=w.first[:,:len(a)]>start
        # Initially absent springs still receive a hypothetical insertion derivative.
        viable=live|(w.first[:,:len(a)]==0)
        dt=.04
        gv=gv+dt*gx
        adj=dt/1.18*((gv[:,a]-gv[:,b])*unit[:,:,None]).sum(-1)
        effect=-adj*raw[...,None]*viable[...,None]
        slope+=effect
        magnitude+=effect.abs()
        evidence+=effect*live[...,None]
        accumulated+=adj.abs()*viable[...,None]
        direction=adj[...,None]*unit[:,:,None]*live[:,:,None,None]
        dx=direction*k[:,:,None,None]
        dv=direction*vis[:,:,None,None]
        gx.index_add_(1,a,-dx)
        gx.index_add_(1,b,dx)
        gv.index_add_(1,a,-dv)
        gv.index_add_(1,b,dv)
    h=node_work(m,p,base,est,ops,-evidence[...,None])
    q=torch.stack((slope[:,m.edges],magnitude[:,m.edges],accumulated[:,m.edges]),-1)
    return h,q.asinh().clamp(-8.,8.)


def diagnostics(app,shown,bundle):
    m,rig,p,packets,g,cam,q,frames=shown
    est,w,data,signal=bundle
    base=solid(app)
    pn,pe,ops=low_load(m,p,base,est,signal)
    if m.cut!=g.cut:
        ops=operators(g,q,base,est["material"])
    an,ae=impact(g,q,base,est,w,data,ops)
    mu,sd=est["material"],est["sd"]
    prob=est["prob"].clamp(1.e-5,1.-1.e-5)
    u,v=m.u,m.w
    count=mu.new_zeros(len(mu),len(m.core),4)
    for side in (u,v):
        terms=(prob,prob*(1.-prob),est["absent"].float(),torch.ones_like(prob))
        count.index_add_(1,side,torch.stack(terms,-1))
    freq=count[...,:3]/count[...,3:].clamp_min(1.)
    mat=p["materials"].flatten(1)[:,None].expand(-1,len(m.core),-1)
    node=torch.cat((mu[...,None],sd[...,None]*4.,freq*4.,mat),-1)
    bond=torch.stack((prob,prob.logit().clamp(-8.,8.),est["absent"].float(),mu[:,u],mu[:,v],
                      4.*sd[:,u],4.*sd[:,v]),-1)
    return dict(node=node,bond=bond,series_n=torch.cat((pn,an),-1),series_e=torch.cat((pe,ae),-1))
