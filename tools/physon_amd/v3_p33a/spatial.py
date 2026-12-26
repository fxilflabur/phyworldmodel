"""Sparse edge and coarse-context attention on the fixed undirected physical mesh.

No dense [E,E] tensor. Every fine neighbor slot belongs to a distinct live
incident bond. Coarse tokens are reached along exactly these surviving paths.
"""
import numpy as np
import torch
from torch import nn

TYPES=("Mean","A2","A3","A4")
WIDTH={"Mean":161,"A2":149,"A3":115,"A4":103}
DIM=8
LANES=38


def attach(m):
    if hasattr(m,"near_bonds"):
        return m
    endpoints=torch.stack((m.s,m.d),1).cpu().numpy()
    incidence=m.inc.cpu().numpy()
    ring=incidence[endpoints].reshape(m.e,-1)
    node=np.repeat(endpoints,incidence.shape[1],axis=1)
    drop=(ring==np.arange(m.e)[:,None])
    assert np.all(drop.sum(1)==2)
    edge=ring[~drop].reshape(m.e,LANES)
    join=node[~drop].reshape(m.e,LANES)
    allowed=edge<m.e
    edge=np.where(allowed,edge,0)
    uv=endpoints[edge]
    other=uv.sum(2)-join
    assert np.all(((uv[:,:,0]==join)|(uv[:,:,1]==join))|~allowed)
    assert np.all(((other>=0)&(other<m.n))|~allowed)
    assert np.all((edge!=np.arange(m.e)[:,None])|~allowed)
    # Each adjacent edge is unique in a simple undirected graph.
    check=np.sort(np.where(allowed,edge,m.e),axis=1)
    assert np.all((np.diff(check,axis=1)>0)|(check[:,:-1]==m.e))
    m.near_bonds=torch.as_tensor(edge,device=m.device,dtype=torch.long)
    m.near_nodes=torch.as_tensor(np.where(allowed,other,0),device=m.device,dtype=torch.long)
    m.near_valid=torch.as_tensor(allowed,device=m.device)
    # Frame-invariant coarse cell center, local position, wall distances, boundary bits.
    ctr=m.ref[m.block].mean(1)[m.parent]
    m.coarse_geometry=torch.cat((ctr/20.,(m.ref-ctr)/2.,(19.5-ctr.abs())/20.,(ctr.abs()>17.).float()),1)
    assert m.coarse_geometry.shape==(m.n,8)
    return m


def reduce_slots(query,keys,values,index,mask,weighted):
    # The key projection is calculated once per physical bond, before selecting rows.
    row=torch.arange(len(values),device=values.device)[:,None,None]
    if weighted:
        scores=(keys[row,index]*query[:,:,None]).float().sum(-1)*(DIM**-.5)
        # Finite sentinel avoids NaNs for empty neighborhoods. Explicitly zero the padded weights.
        weight=scores.masked_fill(~mask,-1.e20).softmax(-1)*mask
    else:
        weight=mask.float()/mask.sum(-1,keepdim=True).clamp_min(1)
    val=values[row,index]
    return (val*weight[...,None].to(val.dtype)).float().sum(-2)


class Spatial(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in TYPES
        self.kind=kind
        self.weighted=kind!="Mean"
        self.coarse=kind in ("A3","A4")
        self.cross=kind=="A4"
        self.v=nn.Linear(26,DIM)
        if self.weighted:
            self.q=nn.Linear(26,DIM)
            self.k=nn.Linear(26,DIM)
        if self.coarse:
            self.cv=nn.Linear(40,DIM)
        if self.cross:
            self.cq=nn.Linear(26,DIM)
            self.ck=nn.Linear(40,DIM)
        size=26+DIM*(1+self.coarse)
        self.out=nn.Sequential(nn.Linear(size,WIDTH[kind]),nn.SiLU(),nn.Linear(WIDTH[kind],2))

    def project(self,m,z,base,dyn,extra,raw):
        inp=torch.cat((base,dyn,extra,raw),-1)
        pk=self.k(inp) if self.weighted else None
        pv=self.v(inp)
        ck=cv=None
        if self.coarse:
            state=torch.cat((z,m.coarse_geometry[None].expand(len(z),-1,-1)),-1)
            cv=self.cv(state)
            ck=self.ck(state) if self.cross else None
        return inp,pk,pv,ck,cv

    def messages(self,m,projection,active,keys):
        inp,pk,pv,ck,cv=projection
        row=torch.arange(len(inp),device=inp.device)[:,None]
        local=inp[row,keys]
        idx=m.near_bonds[keys]
        valid=m.near_valid[keys]&active[row[:,:,None],idx]&active[row,keys,None]
        q=self.q(local) if self.weighted else None
        fine=reduce_slots(q,pk,pv,idx,valid,self.weighted)
        coarse=None
        if self.coarse:
            cq=self.cq(local) if self.cross else None
            coarse=reduce_slots(cq,ck,cv,m.near_nodes[keys],valid,self.cross)
        return local,fine,coarse

    def refine(self,m,projection,raw,active,keys):
        sel,fine,coarse=self.messages(m,projection,active,keys)
        x=torch.cat((sel,fine,coarse),-1) if self.coarse else torch.cat((sel,fine),-1)
        b=torch.arange(len(raw),device=raw.device)[:,None]
        correction=self.out(x).float()
        return raw[b,keys]+correction*active[b,keys,None]

    def forward(self,m,z,base,dyn,extra,raw,active,keys):
        return self.refine(m,self.project(m,z,base,dyn,extra,raw),raw,active,keys)
