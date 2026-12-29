"""Observation-conditioned sensitivities at a neutral, label-independent forecast.

They are deterministic features, not hidden parameters and not a second learned model.
"""
import torch
from world24 import pairs,composition,coefficients
from probe16 import PULSE,MAG


def tangent(m,p,net,prob,missing,table):
    sel=m.b<m.bound
    a,b=m.a[sel],m.b[sel]
    prop=coefficients(m,p,prob,table,False)[:,sel].contiguous()
    rest=m.rest[sel]
    u=(m.ref[b]-m.ref[a])/rest[:,None]
    static=prop.new_zeros(len(prop),len(a),4,5)
    static[...,4]=rest[None,:,None]-1.
    key,_,vis=net.response(prop,static)
    k=key/rest[None]
    dv=m.ref.new_zeros(m.bound,3,3)
    q=m.ref[:m.bound]
    for i in range(3):
        face=q[:,i].abs()==q[:,i].abs().max()
        dv[:,i,i]=-q[:,i].sign()*face*MAG
        dv[:,i,(i+1)%3]=dv[:,i,i]*q[:,(i+2)%3]*.29
    w=torch.ones_like(k)
    w[:,m.edges]=1.-missing
    return a,b,u,k,vis,dv,w,prop


def forward(op,retain):
    a,b,unit,k,c,initial,w,_=op
    h=.01/1.18
    v=initial[None].expand(len(k),-1,-1,-1)
    x=torch.zeros_like(v)
    tape=[]
    samples=[]
    for t in range(1,97):
        dx=((x[:,b]-x[:,a])*unit[None,:,None,:]).sum(-1)
        dv=((v[:,b]-v[:,a])*unit[None,:,None,:]).sum(-1)
        if retain:
            tape.append((dx,dv))
        raw=(k[:,:,None]*dx+c[:,:,None]*dv)*w[:,:,None]
        pair=raw[...,None]*unit[None,:,None,:]
        f=torch.zeros_like(x)
        f.index_add_(1,a,pair)
        f.index_add_(1,b,-pair)
        v=v+h*f
        x=x+.01*v
        if t in PULSE:
            samples.append(x)
    return torch.stack(samples,2),tape


def gradients(op,tape,d):
    a,b,unit,k,c,_,w,_=op
    h=.01/1.18
    gx,gv=torch.zeros_like(d),torch.zeros_like(d)
    scalar=d.new_zeros(len(d),len(a),4,3,2)
    cart=unit[None,:,None,None]
    for i in range(95,-1,-1):
        if i+1 in PULSE:
            j=PULSE.index(i+1)
            gx[:,:,j]+=d[:,:,j]
        gv=gv+.01*gx
        g=h*((gv[:,a]-gv[:,b])*cart).sum(-1)
        dx,dv=tape[i]
        scalar[...,0]+=g*dx[:,:,None]
        scalar[...,1]+=g*dv[:,:,None]
        force=cart*(g*w[:,:,None,None])[...,None]
        for adj,co in ((gx,k),(gv,c)):
            f=force*co[:,:,None,None,None]
            adj.index_add_(1,a,-f)
            adj.index_add_(1,b,f)
    return scalar


def basis(m,p,net,image,initial=None):
    b,k=p["materials"].shape[:2]
    table=pairs(p["materials"],net)
    flat=m.ref.new_full((b,len(m.core),k),1./k)
    blank=m.ref.new_zeros(b,len(m.edges))
    if initial is None:
        center,missing=flat,blank
    else:
        center,missing=initial["prob"],initial["gaps"]
    op=tangent(m,p,net,center,missing,table)
    estimate,tape=forward(op,True)
    nominal=estimate if initial is None else forward(tangent(m,p,net,flat,blank,table),False)[0]
    a,c,unit,key,vis,_,w,prop=op
    obs=image.transpose(2,3)
    scale=.00085
    err=(obs[...,:3]-(estimate-nominal)[:,m.faces])/scale
    d=torch.zeros_like(estimate)
    d[:,m.faces]=obs[...,3:]*err/(1.+err.square()).sqrt()/scale
    slope=gradients(op,tape,d)
    force=slope*torch.stack((key,vis),-1)[:,:,None,None,:]
    prob=composition(m,p,center)[:,:m.bound]
    # Candidate-pure endpoint against the current distribution of its neighbor.
    mixtures=torch.bmm(prob.double(),table[..., [0,4]].double().reshape(b,k,k*2)).reshape(b,m.bound,k,2).float()
    now=prop[..., [0,4]].clamp_min(.01)
    nodal=d.new_zeros(b,m.bound,4,3,4)
    per_type=d.new_zeros(b,m.bound,k,4,3,2)
    score=force*w[:,:,None,None,None]
    summary=torch.cat((score,score.abs()),-1)
    for s,t in ((a,c),(c,a)):
        nodal.index_add_(1,s,summary)
        # Only the unknown endpoint needs a material-dependent sensitivity.
        chosen=torch.where(m.mask[s])[0]
        deviation=mixtures[:,t[chosen]]/now[:,chosen,None,:]-1.
        gain=(score[:,chosen,None]*deviation[:,:,:,None,None]).sum(-1)
        per_type.index_add_(1,s[chosen],torch.stack((gain,gain.abs()),-1))
    edge=force[:,m.edges]
    tissue=torch.cat((edge,-edge.sum(-1,keepdim=True)),-1)
    convert=lambda z:z.flatten(-2).asinh().clamp(-8.,8.)
    return dict(node=convert(nodal[:,m.core]),typed=convert(per_type[:,m.core]),link=convert(tissue))
