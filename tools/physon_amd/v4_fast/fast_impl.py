"""Swappable inference implementations of exact trained modules. No change to parameters."""
import copy
import torch
from transformer4 import FullTransformer,BondDecoder,ParticleAttention
import fused4
from compare_fast import regular_scores,regular_neighbors,regular_bond


class FastBond(BondDecoder):
    def forward(self,m,node,material,initial,edge):
        inputs=torch.cat((initial,edge,material.float()),-1)
        token=self.embed(inputs)
        h=self.node_norm(node)
        ctx=self.context(h)
        if self.fast_context:
            seed=fused4.context(m,token,ctx)
        else:
            seed=token+.5*(ctx[:,m.s]+ctx[:,m.d])
        qkv=self.qkv(self.norm(seed))
        kv=self.kv(h)
        if self.kernel=="eager":
            value=regular_bond(m,qkv,kv)
        else:
            method,block=self.kernel.split("_")
            value=fused4.bond(m,qkv,kv,method[0]=="1",method[1]=="1",int(block))
        return self.read(self.post(seed,value)).float()


class FastParticle(ParticleAttention):
    def forward(self,m,node,edge,active,enabled=True):
        if not enabled:
            return super().forward(m,node,edge,active,enabled)
        packed=self.qkv(self.norm(node))
        bias=self.edge_bias(edge).float()
        if self.score_impl=="eager":
            dot=regular_scores(m,packed,bias,active)
        else:
            dot=fused4.neighbor_scores(m,packed,bias,active.contiguous(),self.score_impl=="tree")
        weights=dot.softmax(2)
        if self.value_impl:
            z=fused4.neighbor_value(m,packed,weights)
        else:
            z=regular_neighbors(m,packed,weights)
        return self.post(node,z)


def create(reference,config):
    assert not reference.training
    net=FullTransformer(reference.law)
    head=FastBond()
    head.fast_context=config.get("context")=="fused"
    head.kernel=config.get("bond","eager")
    net.bonds=head
    layer=FastParticle()
    layer.score_impl=config.get("neighbor_scores","eager")
    layer.value_impl=config.get("neighbor_value")=="fused"
    net.particles=layer
    net.load_state_dict(reference.state_dict(),strict=True)
    return net.eval().requires_grad_(False).cuda()
