"""Per-scene aggregate statistics. Only this side of the interface sees future targets."""
import torch
import numpy as np
from run32 import checkpoints
import core32 as C

SCALES=[.25,.5,1.,2.,4.,8.,16.,32.,64.,128.,256.]
TICKS=(4,8,16,24,32,45)
HORIZONS=("before","after8","after16","end")
COLUMNS=("pos","vel","tp","fp","fn","cross_tp","cross_fp","cross_fn","given","true","early","exact","late",
         "abs_time","signed_time","nll","active","whole_pos","whole_vel","tail_pos","first_miss")


def calibration_curve(res,d,scales=SCALES):
    """Cumulative NLL for a frozen trajectory. No effect on the physical commit."""
    steps=torch.tensor(TICKS,device=res["x"].device)*4
    mask=(d["first"]>C.EARLY)[:,None]
    y=d["first"][:,None]<=steps[None,:,None]+C.EARLY
    h=res["cum"][:,steps]
    count=mask.sum()*len(steps)
    out=[]
    for scale in scales:
        p=(-torch.expm1(-scale*h)).clamp(1.e-6,1.-1.e-6)
        nll=(torch.where(y,-p.log(),-torch.log1p(-p))*mask).double()
        out.append(nll.sum()/count)
    values=torch.stack(out).cpu().tolist()
    i=int(np.argmin(values))
    return dict(scales=list(scales),nll=values,chosen=scales[i],minimum=values[i],at_two=values[scales.index(2.)])


def truth(d,at=C.EARLY):
    times,valid,e=checkpoints(d,at)
    keep=[0,3,4,5]
    return times[:,keep],valid[:,keep]


def whole_window(y,d,at=C.EARLY):
    x=(y["x"][:,1:]-d["x"][:,at+1:]).norm(dim=-1)
    v=(y["v"][:,1:]-d["v"][:,at+1:]).norm(dim=-1)
    return x.mean((1,2)),v.mean((1,2)),x[:,-32:].mean((1,2))


def scene(m,res,d,scale=None,at=C.EARLY):
    t,valid=truth(d,at)
    n,h=t.shape
    row=torch.arange(n,device=t.device)[:,None]
    init=(d["first"]>at)[:,None]
    a=d["first"][:,None].long()
    p=res["first"][:,None].long()
    yes=init&(a<=t[...,None])
    report=init&(p<=t[...,None])
    tp=yes&report
    fp=report&~yes
    fn=yes&~report
    dt=(p-a).float()*.25
    pos=(res["x"][row,t-at]-d["x"][row,t]).norm(dim=-1).mean(-1)
    vel=(res["v"][row,t-at]-d["v"][row,t]).norm(dim=-1).mean(-1)
    nll=pos.new_zeros(n,h)-1.
    if scale is not None:
        prob=(-torch.expm1(-scale*res["cum"][row,t-at])).clamp(1.e-6,1.-1.e-6)
        nll=(torch.where(yes,-prob.log(),-torch.log1p(-prob))*init).double().sum(-1)
    w=whole_window(res,d,at)
    vals=[pos,vel,tp.sum(-1),fp.sum(-1),fn.sum(-1),tp[...,m.cross].sum(-1),fp[...,m.cross].sum(-1),
          fn[...,m.cross].sum(-1),report.sum(-1),yes.sum(-1),((dt<0)&tp).sum(-1),((dt==0)&tp).sum(-1),
          ((dt>0)&tp).sum(-1),(dt.abs()*tp).sum(-1),(dt*tp).sum(-1),nll,
          init.sum(-1).expand(n,h),*[q[:,None].expand(n,h) for q in w],(~report.any(-1)&yes.any(-1))]
    assert len(vals)==len(COLUMNS)
    out=torch.stack([v.double() for v in vals],-1)
    assert torch.isfinite(out).all()
    return out.cpu().numpy()


def prefix_evidence(m,prefix,critical,answer,at):
    # The estimator sees only current and past observed frames.
    x=prefix["x"]
    active=prefix["first"]>at
    stretch=m.geometry(x[:,-1])[0]
    prior=m.geometry(x[:,-2])[0]
    gain=prefix["damage"][:,-1].float()-prefix["damage"][:,-2].float()
    on=(gain>1.e-6)&active
    any_evidence=(prefix["damage"][:,-1]>0)&active
    estimate=(.625*prior+.375*stretch-gain/.3)/.55
    y=active&(answer<=256)
    hint=(estimate-critical).abs()
    return torch.stack([v.double().sum(1) for v in (active,any_evidence,on,y,y&on,y&any_evidence,
                                                   hint*on,(hint<.001)&on)],1).cpu().numpy()
