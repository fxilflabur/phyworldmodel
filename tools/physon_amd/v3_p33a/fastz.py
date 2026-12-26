"""Candidate implementation for inference only, preserving arithmetic and softmax layout.

Flatten batch offsets into a single gather index for coalesced feature-row
selection. Adopt only after an exact full-rollout comparison with spatial.py.
"""
import torch
from spatial import Spatial,DIM


def rows(bank,ind):
    output=bank.reshape(-1,bank.shape[-1]).index_select(0,ind.reshape(-1))
    return output.view(*ind.shape,-1)


def reduce_flat(q,k,v,index,valid,weighted):
    if weighted:
        scores=(rows(k,index)*q[:,:,None]).float().sum(-1)*(DIM**-.5)
        alpha=scores.masked_fill(~valid,-1.e20).softmax(-1)*valid
    else:
        alpha=valid.float()/valid.sum(-1,keepdim=True).clamp_min(1)
    return (rows(v,index)*alpha[...,None].to(v.dtype)).float().sum(-2)


class FlatSpatial(Spatial):
    def messages(self,m,projection,active,keys):
        inp,pk,pv,ck,cv=projection
        offset=torch.arange(len(inp),device=inp.device)[:,None]
        flat=keys+offset*m.e
        sel=rows(inp,flat)
        idx=m.near_bonds.index_select(0,keys.flatten()).reshape(*keys.shape,-1)+offset[...,None]*m.e
        good=m.near_valid.index_select(0,keys.flatten()).reshape(*keys.shape,-1)
        valid=good&active.flatten().index_select(0,idx.flatten()).reshape_as(idx)&active.gather(1,keys)[...,None]
        q=self.q(sel) if self.weighted else None
        fine=reduce_flat(q,pk,pv,idx,valid,self.weighted)
        coarse=None
        if self.coarse:
            near=m.near_nodes.index_select(0,keys.flatten()).reshape(*keys.shape,-1)+offset[...,None]*m.n
            cq=self.cq(sel) if self.cross else None
            coarse=reduce_flat(cq,ck,cv,near,valid,self.cross)
        return sel,fine,coarse
