"""All reference-based reductions run outside transition and observation code."""
import numpy as np
import torch
from metrics14 import pack,score3,score11
from matter16 import Interior


def vdist(a,b):
    return (a-b).norm(dim=-1).mean(-1)


def aligned(x,t):
    # Row-vector proper rotation. Center separately at every time and never allow reflection.
    a=x.double()-x.double().mean(-2,keepdim=True)
    b=t.double()-t.double().mean(-2,keepdim=True)
    u,s,vh=torch.linalg.svd(a.transpose(-1,-2)@b,full_matrices=False)
    last=torch.linalg.det(u@vh).sign()
    fixed=torch.cat((u[...,:2],u[...,2:]*last[...,None,None]),-1)
    r=fixed@vh
    return vdist(a,b), (a@r-b).norm(dim=-1),r


def deformation(m,y,t):
    x,v=y["x"][:,:,:m.bound],y["v"][:,:,:m.bound]
    ref,velocity=t["x"][:,:,:m.bound],t["v"][:,:,:m.bound]
    center,pernode,r=aligned(x,ref)
    core=Interior(m)
    shape=pernode.mean(-1)
    hidden=pernode[:,:,core.core].mean(-1)
    outer=pernode[:,:,core.faces].mean(-1)
    pose=(r-torch.eye(3,device=x.device)).square().sum((-1,-2)).sqrt()
    localvel=vdist(v-v.mean(2,keepdim=True),velocity-velocity.mean(2,keepdim=True))
    ids=m.b<m.bound
    a,b=m.a[ids],m.b[ids]
    st=((x[:,:,a]-x[:,:,b]).norm(dim=-1)-(ref[:,:,a]-ref[:,:,b]).norm(dim=-1)).abs()/m.rest[ids]
    live=t["first"][:,None,ids]>(4*torch.arange(41,device=x.device)[None,:,None])
    error=(st*live).sum(-1)/live.sum(-1).clamp_min(1)
    return dict(shape=shape[:,25:].mean(1),centered=center[:,25:].mean(1),
                local_velocity=localvel[:,25:].mean(1),hidden=hidden[:,25:].mean(1),
                exterior=outer[:,25:].mean(1),pose=pose[:,25:].mean(1),
                strain=error[:,25:].mean(1),last_shape=shape[:,-1],stop_shape=shape[:,24],
                centroid=vdist(x.mean(2)[:,25:],ref.mean(2)[:,25:])),shape


def rank_quality(p,target):
    # Non-interpolated average precision, ties pooled at the end of each score group.
    v,ix=p.sort(dim=1,descending=True)
    tp=target.gather(1,ix).float().cumsum(1)
    j=torch.arange(1,p.shape[1]+1,device=p.device)[None]
    end=torch.cat((v[:,:-1]!=v[:,1:],torch.ones_like(v[:,:1],dtype=torch.bool)),1)
    precision=tp/j
    at_end=torch.where(end,j,j.new_full((),p.shape[1])).flip(1).cummin(1).values.flip(1)-1
    return (precision.gather(1,at_end)*target.gather(1,ix)).sum(1)/tp[:,-1].clamp_min(1.)


def inverse(y,d,policy):
    truth=d["material"]
    missing=d["gap"]
    err=policy["material"]-truth
    sd=policy["sd"].clamp_min(.01)
    p=policy["prob"]
    pred=policy["absent"]
    q=p.clamp(1e-6,1.-1e-6)
    y0=missing.float()
    pshift=torch.stack([(w[::2]-w[1::2]).abs().mean(1) for w in (policy["material"],p)],1)
    return dict(mse=err.square().mean(1),mae=err.abs().mean(1),pattern=(err-err.mean(1,keepdim=True)).square().mean(1),
          sd=sd.mean(1),covered=(err.abs()<=1.645*sd).float().mean(1),nll_m=(sd.log()+.5*(err/sd).square()).mean(1),
          missing_mse=(p-y0).square().mean(1),ap=rank_quality(p,missing),
          nll_e=-(y0*q.log()+(1.-y0)*torch.log1p(-q)).mean(1),
          etp=(pred&missing).sum(1),efp=(pred&~missing).sum(1),efn=(~pred&missing).sum(1),
          predicted=pred.sum(1),missing=missing.sum(1),diff_m=pshift[:,0].repeat_interleave(2),diff_e=pshift[:,1].repeat_interleave(2))


def stat15(m,y,d):
    core=score3(y,d["truth"])
    geom,trace=deformation(m,y,d["truth"])
    local=y["local"]
    centroid=max(float(local[:,:,:m.bound,:].mean(2).abs().amax()),float(local[:,:,m.bound:,:].mean(2).abs().amax()))
    assert centroid<2.e-6
    v,n=pack(**core,**geom,dx=local[...,:3].norm(dim=-1).mean((1,2)),
             dv=local[...,3:].norm(dim=-1).mean((1,2)),
             impulse_in=y["jumps"][...,2].sum(1))
    return v,n,trace.cpu().numpy()


def stat16(y,d,policy):
    values,labels=pack(**score3(y,d["truth"]),**inverse(y,d,policy))
    return values.reshape(-1,2,len(labels)).mean(1),labels


def force17(m,y,d):
    # Record for each of the 64 future substeps before its own fracture commit.
    force,loss=y["post_force"],y["post_loss"]
    assert force.shape==(len(d["x"]),64,m.e)
    stamp=torch.arange(192,256,device=force.device)[None,:,None]
    target=d["first"][:,None]
    old=(target<=192)&(target>128)
    recent=(target>192)&(target<=stamp)
    support=target>stamp
    prior=(force*old).sum(2)
    later=(force*recent).sum(2)
    harm=(loss*support).sum(2)
    assert torch.isfinite(force).all() and torch.isfinite(loss).all()
    assert not (force*(y["first"][:,None]<=stamp)).any()
    assert loss.min()>=0. and loss.max()<=1.
    # The teacher uses 2 * material scale * elongation. Truth is consulted here only.
    x=d["x"][:,48:64]
    st=(x[:,:,m.s]-x[:,:,m.d]).norm(dim=-1)/m.rest-1.
    actual=(st*d["true_k"][:,None]).abs()
    healthy=(target>stamp[:,::4])
    wrong=(actual-force[:,::4]).abs()*healthy
    t=(prior+later)
    v,names=score11(y,d)
    q=torch.as_tensor(v,device=force.device)
    raw={name:q[:,i] for i,name in enumerate(names)}
    torch.testing.assert_close(harm[:,-1].double(),raw["lost255"],rtol=1e-5,atol=1e-5)
    torch.testing.assert_close(t[:,-1].double(),raw["drag255"],rtol=1.e-5,atol=1.e-5)
    metrics,cols=pack(**raw,old_impulse=.03*prior.double().sum(1),new_impulse=.03*later.double().sum(1),
          leakage=.03*t.double().sum(1),support_cost=harm.double().mean(1),
          healthy_force=wrong.double().sum((1,2))/healthy.sum((1,2)).clamp_min(1),
          healthy_target=(actual*healthy).double().sum((1,2))/healthy.sum((1,2)).clamp_min(1))
    return metrics,cols,torch.stack((prior,later,harm),-1).double().cpu().numpy()


def means(values,names):
    row=dict(zip(names,values.mean(0).tolist()))
    tp,fp,fn=[row[k] for k in ("tp","fp","fn")]
    row["f1"]=2*tp/max(2*tp+fp+fn,1.e-9)
    return row
