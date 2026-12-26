"""Keep the full physical batch. Fused attention, bounded material and decoder workspaces."""
import torch
from torch import nn
from fast_impl import create


class Sliced(nn.Module):
    def __init__(self,block,size,prefix=False):
        super().__init__()
        self.block=block
        self.size=size
        self.prefix=prefix

    def forward(self,*args,**kwargs):
        if self.prefix:
            return torch.cat([self.block(piece,**kwargs) for piece in args[0].split(self.size)],0)
        m,node,material,initial,edge=args
        return torch.cat([self.block(m,*parts) for parts in zip(*(t.split(self.size) for t in (node,material,initial,edge)))],0)


def chunked(network,config,option):
    result=create(network,config)
    if option in ("prefix","decoder32","decoder16"):
        result.bond_time=Sliced(result.bond_time,16,True)
    if option in ("decoder32","decoder16"):
        result.bonds=Sliced(result.bonds,int(option[7:]))
    return result.requires_grad_(False).eval()
