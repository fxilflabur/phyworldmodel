"""Masked spatial propagation and finite histories for variable local fragments."""
import math
import os
from pathlib import Path
import torch
from torch.nn import functional as F
from core32 import W,S,P31,S31,P31_LOCK,read_json,pack,digest,N,E,DT
from common import ALPHA,BETA
from model31 import TemporalAP,DELTA


# Retained for reproducing the supervised feature cache. Rollouts disable mixed precision.
MIXED=True


class Components:
    """One current owner per physical node. Every live cross bond contributes to one interface."""
    def __init__(self,m,active):
        self.m=m
        self.batch=len(active)
        device=m.device
        lab=m.pieces(active)
        base=torch.arange(len(active),device=device)[:,None]*N
        same=(lab==torch.arange(N,device=device)[None]).flatten()
        ix=same.long().cumsum(0)-1
        self.roots=torch.where(same)[0]
        self.region=ix[(lab+base).flatten()]
        self.n=len(self.roots)
        self.origin=self.roots//N
        self.cell=m.parent[self.roots%N]
        self.mass=torch.bincount(self.region,minlength=self.n).float()
        self.s=self.region.view(-1,N)[:,m.s]
        self.d=self.region.view(-1,N)[:,m.d]
        # Compact current pairs including diagonal neighbors. No averaging across a cut.
        keys=self.s[:,m.cross]*self.n+self.d[:,m.cross]
        codes,num=torch.unique(keys[active[:,m.cross]],return_counts=True)
        u,v=codes//self.n,codes%self.n
        # Orient canonical pairs; for a particular neighboring block the smaller global
        # node index may occur at either endpoint. Both directions are scattered.
        self.fr=torch.cat((u,v))
        self.to=torch.cat((v,u))
        diff=self.cell[self.fr]-self.cell[self.to]
        dr=self.cell[self.fr]//10-self.cell[self.to]//10
        dc=diff-10*dr
        self.slot=(dr+1)*3+(dc+1)
        self.weight=num.repeat(2).float()/torch.where(dr*dc==0,34.,5.)
        self.capacity=active.new_zeros(self.n,dtype=torch.float32)
        self.capacity.index_add_(0,self.to,self.weight)
        self.active=active

    def nodes(self,values):
        vv=values.reshape(-1,values.shape[-1])
        y=vv.new_zeros((self.n,vv.shape[-1]))
        return y.index_add_(0,self.region,vv)/self.mass[:,None]

    def edges(self,values,maximize=False):
        v=values.reshape(-1,values.shape[-1])
        out=v.new_zeros((self.n,v.size(-1)))
        for ind in (self.s,self.d):
            idx=ind.flatten()
            if maximize:
                out.scatter_reduce_(0,idx[:,None].expand(-1,v.size(-1)),v,reduce="amax",include_self=True)
            else:
                out.index_add_(0,idx,v)
        return out

    def propagate(self,h,weight,bias):
        # One convolutional kernel slice per physical adjacency direction. Aggregate only
        # across surviving interfaces, attenuated by the remaining parallel paths.
        w=weight.permute(2,3,0,1).reshape(9*weight.size(0),weight.size(1))
        all_directions=F.linear(h,w).view(len(h),9,-1)
        z=all_directions[:,4,:].float()+bias
        x=all_directions[self.fr,self.slot].float()*self.weight[:,None]
        return z.index_add_(0,self.to,x)


def program(mesh,drive):
    """Known schedule only. Exact affine servo reference for the 50-channel input."""
    dev=mesh.device
    amp,ramp=drive["rate"][:,None],drive["ramp"][:,None]
    clock=torch.arange(257,device=dev,dtype=torch.float32)*DT
    phase=(clock[None]/ramp).clamp_max(1.)
    goal=amp*phase
    t=torch.zeros_like(amp[:,0])
    v=t
    scale=[t]
    for g in goal[:,1:].unbind(1):
        v=(v+DT*(4*(g-t)-.6*v))*(1-.35*DT)
        t=t+DT*v
        scale.append(t)
    scale=torch.stack(scale,1)
    coarse=scale[:,::4]
    ph=phase[:,::4]
    a=drive["A"]
    more=torch.stack((drive["rate"]*10,a[:,0,0],a[:,1,1],a[:,0,1],drive["ramp"]/6),-1)
    info=torch.cat((torch.stack((coarse*10,torch.diff(coarse,dim=1,prepend=coarse[:,:1])*100,
                                ph,(ph>=1).float(),amp*(1-ph)*10),-1),more[:,None].expand(-1,65,-1)),-1)
    return dict(eps=goal,axis=drive["axis"],scale=scale,clock=info)


def relative(mesh,controls,x,k):
    return x-mesh.ref-controls["scale"][:,k,None,None]*controls["axis"]


def frame_observation(m,c,xs,ds,alive,f,mask4,mask1,geom=None):
    """xs=(x, x-1, x-2, x-4) in frame units; no later measurement is used."""
    k=f*4
    x,x1,x2,x4=xs
    damage,damage1,damage4=ds
    r=relative(m,c,x,k)
    r1=relative(m,c,x1,k-4)
    r2=relative(m,c,x2,k-8)
    v=r-r1
    force=v-ALPHA*(r1-r2)-BETA*r1
    st=m.geometry(x)[0] if geom is None else geom
    s1=m.geometry(x1)[0]
    s4=m.geometry(x4)[0]
    return dict(x=x,r=r,v=v,force=force,st=st,ds=st-s1,ds4=st-s4,damage=damage,
                dd=damage-damage1,dd4=damage-damage4,m1=mask1,m4=mask4,alive=alive,
                axis=c["axis"],ext=c["clock"][:,f])


def pooled(obs,g):
    s,ds,ds4,d=obs["st"],obs["ds"],obs["ds4"],obs["damage"]
    dd,dd4,active=obs["dd"],obs["dd4"],obs["alive"]
    a=active.float()
    one=torch.ones_like(s)
    vals=torch.stack((one,a,s*a,s.abs()*a,s.square()*a,d*a,d,dd*a,dd4*a,ds*a,ds.square()*a,ds4*a,
                      (s>.05)*a,(s>.06)*a,(s>.07)*a,(d>0)*a,(~active&obs["m1"]).float(),
                      (~active&obs["m4"]).float(),ds.abs()*a),-1)
    summed=g.edges(vals)
    total,live=summed[:,0].clamp_min(1.),summed[:,1]
    avg=summed/live[:,None].clamp_min(1.)
    mx=g.edges(torch.stack((s,s.abs(),d,dd,dd4,ds,-ds,s+4*ds,s.clamp_min(0.)*dd.clamp_min(0.)),-1)
               *a[...,None],maximize=True)
    # Extend the 32-channel AP summary with local support and cross-cell connectivity.
    features=torch.stack((avg[:,2]*18,avg[:,3]*18,avg[:,4].sqrt()*18,mx[:,0]*12,mx[:,1]*12,
                          (mx[:,0]-avg[:,2])*8,mx[:,1]*10,avg[:,5]*200,mx[:,2]*50,summed[:,6]/total*5,
                          (1.-live/total)*8,avg[:,7]*1500,mx[:,3]*350,avg[:,8]*500,mx[:,4]*100,
                          avg[:,9]*300,mx[:,5]*100,mx[:,6]*100,avg[:,10].sqrt()*200,avg[:,11]*100,
                          avg[:,12]*5,avg[:,13]*10,avg[:,14]*20,avg[:,15]*3,
                          g.capacity*.125,g.mass/16,(mx[:,0]-avg[:,2])*40,mx[:,7]*12,mx[:,8]*5000,
                          summed[:,16]*.5,summed[:,17]*.25,avg[:,18]*300),-1).clamp(-20,20)
    node=g.nodes(torch.cat((obs["r"]*55,obs["v"]*1500,obs["force"]*1300,obs["axis"]/20),-1))
    return torch.cat((features,node,obs["ext"][g.origin]),-1)


def frozen(arm,seed,device="cuda"):
    lock=P31/"records/lock.json"
    assert digest(lock)==P31_LOCK
    f=S31/f"models/{arm}_{seed}.pt"
    assert digest(f)==read_json(lock)["weights"][f.name]
    m=TemporalAP(arm)
    m.load_state_dict(pack(f))
    return m.requires_grad_(False).eval().to(device)


class History:
    def __init__(self,m,model,origin):
        self.m=m
        self.model=model
        self.origin=origin
        self.buffer=[]

    @torch.no_grad()
    def append(self,obs,f,readout=True):
        g=Components(self.m,obs["alive"])
        x=pooled(obs,g)
        return self.encoded(x,g,f,readout)

    @torch.no_grad()
    def encoded(self,x,g,f,readout=True):
        b=self.model.base
        with torch.amp.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda and MIXED):
            enc=b.enc(x)
            u=g.propagate(enc,b.msg[0].weight,b.msg[0].bias)
            h=b.norm(enc+g.propagate(F.silu(u),b.msg[2].weight,b.msg[2].bias))
            # Map each child to its own ancestor in each earlier frame. No tensor is
            # shared for writing after a split. Persistent identities are node IDs.
            self.buffer=(self.buffer+[(f,h,g.region)])[-16:]
            if not readout:
                return
            mode=self.model.kind
            def at(lag):
                frame,vec,gid=self.buffer[-1-lag]
                q=vec[gid[g.roots]] if lag else vec
                code=self.model.pe[15-lag].clone()
                if frame>self.origin:
                    code[:,-1]=.1
                return q+code.to(q.dtype)
            token=at(0)
            if mode=="R":
                upd=self.model.delta(token)
            elif mode=="D":
                upd=self.model.delta(torch.cat([token]+[token-at(l) for l in (1,4,15)],-1))
            elif mode=="T":
                xx=torch.stack([at(lag) for lag in range(15,-1,-1)])
                upd=self.model.delta.last(token,self.model.delta.project(xx))
            else:
                raise ValueError(mode)
            out=b.local(h+DELTA*upd)
        return out[g.region].view(g.batch,N,32).float(),g.n


def observed(m,c,data,f):
    times=(4*f,4*f-4,4*f-8,4*f-16)
    xs=tuple(data["x"][:,k] for k in times)
    ds=tuple(data["damage"][:,k].float() for k in (times[0],times[1],times[3]))
    mask=[data["first"]>k for k in (times[0],times[1],times[3])]
    return frame_observation(m,c,xs,ds,mask[0],f,mask[2],mask[1])
