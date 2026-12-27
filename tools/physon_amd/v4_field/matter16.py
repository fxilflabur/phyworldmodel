"""Continuous constitutive mixtures and uncertain, hidden structural edges on the FT10 lattice."""
import torch
from bodies10 import truth_table
from volume13 import Chamber,masks


class Interior:
    def __init__(self,m):
        self.m=m
        core,visible,_=masks(m)
        self.core=core.nonzero().flatten()
        self.outer=visible.nonzero().flatten()
        self.faces=(visible&~m.right).nonzero().flatten()
        self.edges=(core[m.a]&core[m.b]).nonzero().flatten()
        assert (len(self.core),len(self.faces),len(self.edges))==(36,114,227)
        inv=torch.full((m.n,),-1,device=m.device,dtype=torch.long)
        inv[self.core]=torch.arange(36,device=m.device)
        self.a=inv[m.a[self.edges]]
        self.b=inv[m.b[self.edges]]
        self.xyz=m.ref[self.core]
        self.mid=(self.xyz[self.a]+self.xyz[self.b])*.5
        self.direction=self.xyz[self.b]-self.xyz[self.a]
        self.central=self.xyz.abs().amax(-1)<1.1
        self.mask=core

    def check(self,public):
        if set(public)!={"x","v","shell","materials","mass"}:
            raise ValueError("Public state contains a privileged field")
        if (public["shell"][:,self.core]!=-1).any() or not (public["mass"]==1.18).all():
            raise ValueError("Mask every interior descriptor and use the specified common mass")
        if not ((public["shell"][:,~self.mask]==0)|(public["shell"][:,~self.mask]==1)).all():
            raise ValueError("Unrecognized exterior descriptors")

    def chamber(self,public,net,fraction,missing):
        m=self.m
        self.check(public)
        b=len(public["x"])
        if fraction.shape!=(b,36) or missing.shape!=(b,227) or missing.dtype!=torch.bool:
            raise ValueError("36 continuous fractions and 227 boolean connection decisions required")
        if not torch.isfinite(fraction).all() or (fraction<0).any() or (fraction>1.).any():
            raise ValueError("Invalid mixture")
        absent=torch.zeros((b,m.e),device=m.device,dtype=torch.bool)
        absent[:,self.edges]=missing
        z={k:public[k] for k in ("x","v","mass","materials")}
        z.update(category=public["shell"].clamp_min(0),absent=absent)
        world=Chamber(m,z,net)
        # Kinematics, material tables, viscous response and temporal decoder are the frozen parent.
        # Continuous values interpolate three symmetric pair types. Pure endpoints reproduce FT10.
        s=public["shell"].float().clone()
        s[:,self.core]=fraction
        left,right=s[:,m.a],s[:,m.b]
        hi,lo=torch.maximum(left,right),torch.minimum(left,right)
        weights=torch.stack((1.-hi,hi-lo,lo),-1)
        table=truth_table(public["materials"]) if net is None else net.encode(public["materials"])
        world.mat=torch.bmm(weights,table)
        return world


def choose_edges(probability,threshold):
    if probability.ndim!=2 or probability.size(1)!=227 or not torch.isfinite(probability).all():
        raise ValueError("Expected a finite posterior per edge")
    return probability>=threshold


def frame_basis(m,x):
    """Canonical axes from public coordinates at t=0, independent of velocity or material."""
    origin=x[:,0]
    return torch.stack([x[:,25]-origin,x[:,5]-origin,x[:,1]-origin],1)


def specimen(v,basis):
    return torch.einsum("b...j,bkj->b...k",v,basis)


def lab(v,basis):
    return torch.einsum("b...j,bjk->b...k",v,basis)
