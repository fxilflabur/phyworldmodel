"""Material alias and inactive-slot handling at the public input boundary."""
import torch
from world24 import validate


def unique_vocab(m,p,active=None):
    """No ranking. Exact aliases share a physical token, regardless of the visible alias chosen.

    Preserve distinct active descriptors even if there is no visible point of that class. A certified
    inactive slot cannot label an exterior point. Return the physical subset and an explicit alias map.
    """
    validate(m,p)
    b,k=p["materials"].shape[:2]
    table=p["materials"]
    if active is None:
        active=torch.ones((b,k),dtype=torch.bool,device=m.device)
    if active.shape!=(b,k) or active.dtype!=torch.bool or active.device!=m.device or not active.any(1).all():
        raise ValueError("One or more active materials are required for every object")
    if not active.gather(1,p["shell"][:,~m.mask]).all():
        raise ValueError("Inactive material referenced by a visible point")
    same=(table[:,:,None]==table[:,None]).all(3)&active[:,None,:]&active[:,:,None]
    first=active&~torch.tril(same,diagonal=-1).any(-1)
    ranks=first.long().cumsum(1)-1
    reps=torch.where(first[0])[0]
    n=int(first[0].sum())
    if not (first.sum(1)==n).all():
        raise ValueError("Batch objects by number of distinct active physical descriptors")
    # Gather representatives of equivalence classes in encounter order. The learned representation
    # is itself equivariant under any reordering of those classes.
    ids=torch.where(first)[1].view(b,n)
    output=table.gather(1,ids[...,None].expand(-1,-1,2))
    belongs=same.gather(2,ids[:,None].expand(-1,k,-1))
    mapping=belongs.long().argmax(2)
    shell=p["shell"]
    remap=torch.where(shell>=0,mapping.gather(1,shell.clamp_min(0)),-1)
    return dict(p,materials=output,shell=remap),belongs


def report_mass(prob,belongs):
    """Report physical mass equally across identical printed names. Those fractions are unidentifiable."""
    matrix=belongs.double()/belongs.sum(1).double().clamp_min(1)[:,None]
    return torch.bmm(prob.double(),matrix.transpose(1,2))


def reidentify(m,p,active,permutation):
    from world24 import relabel
    public=relabel(p,permutation)
    mask=active.gather(1,permutation)
    _,a=unique_vocab(m,p,active)
    _,b=unique_vocab(m,public,mask)
    cross=a.gather(1,permutation[...,None].expand(-1,-1,a.shape[-1]))
    relation=torch.bmm(b.double().transpose(1,2),cross.double())
    if not ((relation>0).sum(1)==1).all() or not ((relation>0).sum(2)==1).all():
        raise ValueError("Not an equivalence-class permutation")
    return public,mask,relation.argmax(2)
