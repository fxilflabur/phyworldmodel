"""Online transfer, deterministic baselines and state-only ablations. No reference input."""
import torch
from common import solid, estimate
from refine22 import refine
from transfer25 import lift, replay, prefix, account, stored, fork
from model25 import propose, apply, DATES

ARMS = ("A","B","C","D","E","F","G","H","I")


def at_rest(w):
    """Never invent a new excitation from a stationary, undeformed target."""
    n = w.m.bound
    x = w.frames[0][0][:,:n]
    signal = torch.stack([torch.maximum((w.frames[t][0][:,:n]-x).norm(dim=-1).amax(1),
                                        w.frames[t][1][:,:n].norm(dim=-1).amax(1))
                          for t in DATES],1)
    return signal.amax(1) < 5.e-5


def correction(net,g,p,est,w,last=False):
    raw = propose(net,g,p,est,w,last=last)
    rest = at_rest(w)
    return tuple(u.masked_fill(rest[:,None,None],0.) for u in raw)


def match_proxy(g,w,z):
    """Diagnostic only. Newton corrections normal to equal elastic-proxy surfaces."""
    trial = fork(z)
    target = sum(stored(w))
    b = g.bound
    mass = trial.mass[:,:b,None].double()
    for _ in range(7):
        remaining = sum(stored(trial))-target
        dist, direction, _ = g.geometry(trial.x,trial.v,g.a,g.b)
        strain = dist/g.rest-1.
        axial = (trial.mat[...,0]*strain*trial.live)[...,None]*direction
        distances, normal, _ = g.geometry(trial.x,trial.v,g.i,g.j)
        push = (trial.spring*(1.-distances).clamp_min(0.))[...,None]*normal
        force = (g.scatter(axial,g.a,g.b)-g.scatter(push,g.i,g.j))[:,:b].double()
        descent = force/mass-force.sum(1,keepdim=True)/mass.sum(1,keepdim=True)
        alpha = remaining/(force*descent).sum((1,2)).clamp_min(1.e-12)
        limit = .01/descent.norm(dim=-1).amax(1).clamp_min(1.e-12)
        step = torch.maximum(torch.minimum(alpha,limit),-limit)
        step = step.masked_fill(remaining.abs()<1.e-6,0.)
        trial.x[:,:b] += (descent*step[:,None,None]).float()
    return trial.x,trial.v


def setup(app,g,p,rig,images):
    m = g.old
    net = solid(app)
    _, est = estimate(app,m,rig,p,images)
    w, short = prefix(m,p,est,net)
    return est,w,short


def alternatives(g,p,est,w,short,net,gain,arms=ARMS):
    """E has a separate prefix. H is a diagnostic with access to that expensive proposal."""
    if set(arms)-set(ARMS):
        raise ValueError("unknown arm")
    if "A" in arms:
        z,_ = refine(g,w)
        yield "A",z,account(g,w,z)
    if "B" in arms:
        yield "B",*lift(g,w)
    if "C" in arms:
        yield "C",*lift(g,w,replay(g,short))
    if {"D","F","I"} & set(arms):
        delta = correction(net,g,p,est,w)
        z, ledger = lift(g,w,apply(g,w,delta,gain))
        if "D" in arms:
            yield "D",z,ledger
        if "F" in arms:
            yield "F",*lift(g,w,apply(g,w,delta,gain,continuous=True))
        if "I" in arms:
            yield "I",*lift(g,w,match_proxy(g,w,z))
    if "G" in arms:
        latest = correction(net,g,p,est,w,last=True)
        yield "G",*lift(g,w,apply(g,w,latest,gain))
    if {"E","H"} & set(arms):
        early,_ = refine(g,g.old.world(p,w.net,est["material"],est["absent"]))
        early.advance(80)
        if early.fault.any() or float(early.res.max())>2.e-5:
            raise RuntimeError("invalid early prediction")
        if "E" in arms:
            yield "E",early,None
        if "H" in arms:
            yield "H",*lift(g,w,(early.x,early.v))
