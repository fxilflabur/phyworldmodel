"""Evaluator only. Later observations are inaccessible to the physical world."""
import numpy as np
import torch

COLS=("pos","vel","window","window_vel","whole","pos4","pos8","tp","fp","fn","early_survivor",
      "all_tp","all_fp","all_fn","direct","inferred","physical","time_abs","time_signed",
      "kin_delta","kin_abs","kin_true","kin_pred","post48","v48","future_true","future_pred")
PACK=("seen","known","reported","direct","inferred","conflict","dx","dv","dk","abs_dk","updated",
      "pre","post","pre_vel","post_vel","k_abs","c_abs","k_sd","c_sd","cov_k","cov_c",
      "base_k","base_c","pairs","q_error","q_prior","q_n","k_sq","c_sq","k_nll","c_nll",
      "count","new_event","true_event")


def norm(x):
    return x.norm(dim=-1).mean(-1)


def matrix(cols,x):
    assert len(cols)==len(x)
    return torch.stack([a.double() for a in x],1)


def score(y,d):
    true=d["first"]
    got=y["first"]
    ce=y["cause"]
    assert (ce>0).equal((got>128)&(got<=256))
    pos=norm(y["x"][:,1:]-d["x"][:,33:])
    vel=norm(y["v"][:,1:]-d["v"][:,33:])
    actual=true<=256
    possible=true>192
    yes=(possible&actual)
    report=(got>192)&(got<=256)&possible
    tp=report&yes
    early=(got<=192)&possible
    init=true>128
    any_pred=init&(got<=256)
    any_true=init&actual
    dt=(got.float()-true.float())/4.
    kp=.5*y["v"][:,-1].square().sum(-1).mean(1)
    kr=.5*d["v"][:,64].square().sum(-1).mean(1)
    rows=[pos[:,-1],vel[:,-1],pos[:,16:].mean(1),vel[:,16:].mean(1),pos.mean(1),pos[:,19],pos[:,23],
          tp.sum(-1),(report&~yes).sum(-1),(~report&yes).sum(-1),early.sum(-1),
          (any_pred&any_true).sum(-1),(any_pred&~any_true).sum(-1),(~any_pred&any_true).sum(-1),
          (ce==2).sum(-1),(ce==3).sum(-1),(ce==1).sum(-1),
          (dt.abs()*tp).sum(-1),(dt*tp).sum(-1),kp-kr,(kp-kr).abs(),kr,kp,pos[:,15],vel[:,15],
          yes.sum(-1),report.sum(-1)]
    return matrix(COLS,rows)


def packet_score(m,y,d,packets):
    true=d["first"]
    k,c=d["target"].unbind(-1)
    out=[]
    assert len(packets)==len(y["logs"])
    for pkt,(f,summary,before,v0,x,v,params,valid,count,pred) in zip(packets,y["logs"]):
        goal,speed=d["x"][:,f],d["v"][:,f]
        mk,mc,sk,sc,q=params.unbind(-1)
        # Same support for all methods. Untouched and prematurely cut bonds retain
        # their last estimates, including the common prior if they had no observations.
        alive=true>4*f
        def total(a):
            return (a*alive).double().sum(1)
        # Evaluate missed-link probabilities where evidence arrived and no direct
        # bit was supplied. Reconstruct eligibility just before the observer committed.
        assert f==pkt.frame
        was=(pred>4*f)|((pred==4*f)&(y["cause"]==3))
        mask=(pkt.seen[:,m.s]|pkt.seen[:,m.d])&~pkt.known&was
        missed=(true<=4*f).float()
        qerr=(q-missed).square()
        base=missed.square()
        nq=mask.sum(1)
        mse=(qerr*mask).double().sum(1)
        ms0=(base*mask).double().sum(1)
        rows=[*summary.unbind(1),norm(before-goal),norm(x-goal),norm(v0-speed),norm(v-speed),
              total((mk-k).abs()),total((mc-c).abs()),total(sk),total(sc),
              total((mk-k).abs()<=1.645*sk),total((mc-c).abs()<=1.645*sc),total((2.-k).abs()),
              total((.072-c).abs()),alive.sum(1),mse,ms0,nq,total((mk-k).square()),total((mc-c).square()),
              total(.5*((mk-k)/sk).square()+torch.log(sk/.32)),total(.5*((mc-c)/sc).square()+torch.log(sc/.012)),
              count.float().sum(1),((pred>4*(f-4))&(pred<=4*f)).sum(1),((true>4*(f-4))&(true<=4*f)).sum(1)]
        out.append(matrix(PACK,rows))
    return torch.stack(out,1)


def results(y,d):
    return score(y,d).cpu().numpy()
