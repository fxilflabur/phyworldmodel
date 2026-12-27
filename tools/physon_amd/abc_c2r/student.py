"""All learned temporal, spatial, and material mappings are Transformer paths.
This module has no reference-law implementation or teacher dependency.
"""
import torch
from torch import nn
from transformer4 import FullTransformer,Temporal,FULL
from plate import H

ARMS=("norm","raw","blind")
PUBLIC={"live","r","control","force","probe"}


def subset(z,idx):
    return {k:v[idx] for k,v in z.items()}


def encode(m,x,arm):
    assert set(x)==PUBLIC and arm in ARMS
    live=x["live"]
    y=x["r"]
    g=x["control"]
    force=x["force"] if arm!="blind" else torch.zeros_like(x["force"])
    return y/.05,g/.05,force/.15


class Learner(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=FullTransformer("C")
        self.net.node_time=Temporal(12,32,H,True)
        self.net.bond_time=Temporal(11,16,H)
        self.net.bonds.read=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,18))

    def forward(self,m,x,arm):
        r,cmd,f=encode(m,x,arm)
        b,t,e=r.shape
        live=x["live"]
        old=torch.cat((torch.zeros_like(r[:,:1]),r[:,:-1]),1)
        delta=r-old
        pos=delta.clamp_min(0.)
        # Sensor residuals are derived solely from the public fixture force and command.
        trace=torch.cat((cmd[...,None],f,f.mean(2,keepdim=True)-cmd[...,None]),2)
        # Nominal vertical reaction in the undeformed directions. All inputs measured or public.
        est=(r*.05*4.*m.u0[:,1])@m.conn
        denom=-est[:,:,m.top].reshape(b,t,2,-1).mean(-1)
        residual=(f*.15-denom)/denom.abs().clamp_min(.04)
        residual=(residual*6.).clamp(-4.,4.)
        trace=torch.cat((trace,residual if arm=="norm" else torch.zeros_like(residual)),2)
        raw=torch.stack((r,old,delta,pos,r.square()),-1)
        bond=torch.cat((raw,trace[:,:,None].expand(-1,-1,e,-1)),-1)
        emb=self.net.encode_prefix(bond.transpose(1,2),FULL)
        deg=live.float()@m.conn.abs()
        scale=deg[:,None].clamp_min(1.)
        s=r@m.conn.abs()/scale
        a=delta@m.conn.abs()/scale
        nodes=torch.cat((torch.stack((s,a,s.square()),-1),
                         (m.ref/5.)[None,None].expand(b,t,-1,-1),
                         (deg[:,None,:,None]/8.).expand(-1,t,-1,-1),
                         trace[:,:,None].expand(-1,-1,m.n,-1)),3)
        causal=self.net.encode_frame(nodes,torch.zeros(b,t,device=m.device,dtype=torch.bool),FULL)
        u=m.u0[None].expand(b,-1,-1)
        features=torch.stack((live.float(),m.rest.expand(b,-1),r.amax(1),deg[:,m.s]/8.,deg[:,m.d]/8.,
                              r.mean(1),pos.sum(1)/6.,u[:,:,1].abs()),2)
        edge=torch.cat((features,(m.mids/5.)[None].expand(b,-1,-1),u),2)
        public=torch.cat((nodes[:,-1,:,:6],nodes[:,-1,:,6:8]),2)
        out=self.net.transition(m,causal,emb,edge,public,edge,live,m.graph(live),FULL)
        # Nine ordered knots. Positivity and nonincreasing coefficient priors only.
        raw=out.reshape(b,e,9,2)
        initial=.50+.70*raw[:,:,:1].sigmoid()
        step=.066*(raw[:,:,1:]-.3).sigmoid()
        curve=torch.cat((initial,initial-step.cumsum(2)),2).clamp_min(.1)
        scale=curve.new_tensor([4.,.08])
        return {"table":curve*scale}


def loss(m,net,x,y,method):
    p=net(m,x,method)["table"]
    scale=p.new_tensor([4.,.08])
    weight=p.new_tensor([2.,2.,2.,2.,2.,1.,.5,.25,.25])
    v=((p-y)/scale).square().mean(-1)
    valid=x["live"].float()
    return 1000.*(v*weight*valid[...,None]).sum()/(valid.sum()*weight.sum())
