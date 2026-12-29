"""Constrained, causal FT22 state lifting. No simulator labels are consumed here."""
from copy import copy

import torch
from refine22 import refine
from memory22 import T, DYNAMIC


def fork(w):
    """One independent continuation without copying the shared constitutive network."""
    z = copy(w)
    for key in DYNAMIC:
        value = getattr(w, key)
        setattr(z, key, None if value is None else value.clone())
    z.trace, z.events, z.frames = [], [], {}
    z.mark()
    return z


def prefix(m, p, est, net):
    if net is None:
        raise ValueError("predicted prefix required")
    w = m.world(p, net, est["material"], est["absent"])
    w.advance(64)
    short = fork(w)
    w.advance(T)
    if w.fault.any() or float(w.res.max()) > 2.e-5:
        raise RuntimeError("invalid prefix")
    return w, short


def replay(g, saved):
    """Use the unchanged FT22 lift at an earlier clock, translating only timestamps."""
    if saved.step != 64 or saved.net is None:
        raise ValueError("expected the predicted step-64 checkpoint")
    temp = fork(saved)
    delta = T-saved.step
    # refine22 only accepts the registered interface at 80. The translated absolute
    # clock gives exactly the desired live masks for the preceding four samples.
    temp.step += delta
    temp.first = torch.where((temp.first>0) & (temp.first<=64), temp.first+delta, temp.first)
    z, _ = refine(g, temp)
    z.step = saved.step
    z.first = saved.first[:, g.parent].clone()
    z.frames = {}
    z.mark()
    z.advance(T)
    if z.fault.any() or float(z.res.max()) > 2.e-5:
        raise RuntimeError("invalid replay")
    return z.x, z.v


def integral(mass, x, v):
    mass, x, v = mass.double()[..., None], x.double(), v.double()
    total = mass.sum(1)
    center = (mass*x).sum(1) / total
    momentum = (mass*v).sum(1)
    spin = (mass*torch.linalg.cross(x, v)).sum(1)
    k = (.5 * mass * v.square()).sum((1,2))
    return total[:, 0], center, momentum, spin, k


def body(old_mass, old_x, old_v, mass, x, v):
    """Closest velocity to a proposal on a fixed-P, fixed-L kinetic sphere."""
    total, center, momentum, spin, target_k = integral(old_mass, old_x, old_v)
    m = mass.double()[..., None]
    new_mass = m.sum(1)
    if (total-new_mass[:,0]).abs().max() > 2.e-6:
        raise ValueError("mass mismatch")
    rel = x.double() - ((x.double()*m).sum(1)/new_mass)[:,None]
    cmv = momentum / new_mass
    inertia = (m*rel).transpose(1,2) @ rel
    inertia = inertia.diagonal(dim1=1,dim2=2).sum(1)[:,None,None] * torch.eye(
        3, device=x.device, dtype=rel.dtype) - inertia
    centered = v.double() - ((v.double()*m).sum(1)/new_mass)[:,None]
    proposed_l = (m*torch.linalg.cross(rel,centered)).sum(1)
    target_l = spin-torch.linalg.cross(center,momentum)
    angular = torch.linalg.solve_ex(inertia, torch.stack((target_l, proposed_l),-1))
    if angular.info.any():
        raise RuntimeError("degenerate body inertia")
    target_w, proposed_w = angular.result.unbind(-1)
    rigid = cmv[:,None]+torch.linalg.cross(target_w[:,None], rel)
    shear = centered-torch.linalg.cross(proposed_w[:,None], rel)
    free_k = target_k-(.5*m*rigid.square()).sum((1,2))
    shear_k = (.5*m*shear.square()).sum((1,2))
    if ((free_k < -1.e-9) | ((shear_k < 1.e-15) & (free_k>1.e-9))).any():
        raise RuntimeError("infeasible kinetic shell")
    scale = (free_k.clamp_min(0.)/shear_k.clamp_min(1.e-15)).sqrt()
    return (center[:,None]+rel).float(), (rigid+scale[:,None,None]*shear).float()


def stored(w):
    """Diagnostic proxy using frozen moduli; contact has a unilateral quadratic term."""
    m = w.m
    length = (w.x[:,m.a]-w.x[:,m.b]).norm(dim=-1)
    strain = length/m.rest-1.
    links = (.5*w.mat[...,0]*m.rest*strain.square()*w.live).double().sum(1)
    dist = (w.x[:,m.i]-w.x[:,m.j]).norm(dim=-1)
    contact = (.5*w.spring*(1.-dist).clamp_min(0.).square()).double().sum(1)
    return links, contact


def account(g, before, after):
    p, q = before, after
    left, right = (integral(w.mass,w.x,w.v) for w in (p,q))
    dm, dc, dp, dl, dk = [v-u for u,v in zip(left,right)]
    ua, ca = stored(p)
    ub, cb = stored(q)
    shift = (q.x[:,g.original[:g.old.bound]]-p.x[:,:g.old.bound]).norm(dim=-1)
    return dict(mass=dm.abs(), center=dc.norm(dim=-1), linear=dp.norm(dim=-1)/p.scale,
                angular=dl.norm(dim=-1)/(p.scale*p.span), kinetic=dk.abs()/left[-1].clamp_min(1.),
                delta_k=dk, spring=ub-ua, contact=cb-ca, jump=shift.mean(1), jump_max=shift.amax(1))


def lift(g, w, proposal=None):
    """Preserve both bodies separately. The FT22 kinetic debit must not survive."""
    if w.step != T or w.net is None:
        raise ValueError("expected the deployed coarse checkpoint")
    z, _ = refine(g, w)
    x, v = (z.x,z.v) if proposal is None else proposal
    if x.shape != z.x.shape or v.shape != z.v.shape or not (x.isfinite().all() & v.isfinite().all()):
        raise ValueError("invalid fine state")
    b, c = g.old.bound, g.bound
    target = body(w.mass[:,:b], w.x[:,:b], w.v[:,:b], z.mass[:,:c], x[:,:c], v[:,:c])
    # The projectile exists unchanged on both grids. No transfer correction may touch it.
    z.x = torch.cat((target[0], w.x[:,b:]),1)
    z.v = torch.cat((target[1], w.v[:,b:]),1)
    z.net_kin = w.net_kin.clone()
    z.mark()
    ledger = account(g, w, z)
    for k in ("mass","center","linear","angular","kinetic"):
        if not bool((ledger[k]<=2.e-6).all()):
            raise RuntimeError(("projection", k, float(ledger[k].max())))
    assert torch.equal(z.first, w.first[:,g.parent])
    assert torch.equal(z.live, w.live[:,g.parent])
    assert torch.equal(z.paid_p,w.paid_p) and torch.equal(z.paid_l,w.paid_l)
    return z, ledger
