"""Autonomous 2-D evolution driven solely by the new Transformer network."""
import torch
from physics4 import (plan,frame_inputs,material_sequence,current,initial_peak,static_inputs,prepare_mesh)
from transformer4 import decode,FULL
import core32 as C


def strict():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)


def balance(x,v,force,ext,nxt):
    norm=force.norm(dim=-1)
    net=force.sum(1).norm(dim=-1)/norm.sum(1).clamp_min(1.e-12)
    torque=(x[...,0]*force[...,1]-x[...,1]*force[...,0]).sum(1).abs()
    torque=torque/(x.norm(dim=-1)*norm).sum(1).clamp_min(1.e-12)
    diff=(nxt-(v+.03*ext)*(1.-.35*.03)).sum(1).norm(dim=-1)
    momentum=diff/(nxt.norm(dim=-1)+v.norm(dim=-1)+.03*ext.norm(dim=-1)).sum(1).clamp_min(1.e-12)
    return torch.stack((net,torque,momentum),1).amax(0)


def initial_history(m,c,obs,frame):
    x=obs["x"]
    return torch.stack([frame_inputs(m,c,x[:,t],x[:,t-1],x[:,t-2],obs["first"]>4*t,t)
                        for t in range(frame-15,frame+1)],1)


def safe(y):
    assert bool(y["finite"])
    assert not y["violations"].any(),y["violations"].tolist()
    assert float(y["residual"].max())<=32*torch.finfo(torch.float32).eps,y["residual"].tolist()
    return y


def check_view(obs,drive,at):
    assert set(obs)=={"x","damage","first"} and set(drive)=={"A","rate","ramp","axis"}
    assert at in (C.EARLY,C.LATE)
    b=len(obs["x"])
    assert obs["x"].shape==(b,at//4+1,C.N,2)
    assert obs["damage"].shape==(b,at//4+1,C.E) and obs["first"].shape==(b,C.E)
    assert ((obs["first"]<=at)|(obs["first"]==257)).all()
    assert torch.isfinite(obs["x"]).all() and torch.isfinite(obs["damage"]).all()
    assert (obs["first"]>=0).all()


@torch.no_grad()
def forecast(m,net,obs,drive,at,*,limit,commit=True,access=FULL,stop=256,debug=False,
             stepper=None):
    """Only measured prefixes and the public action plan enter this interface.

    The optional stepper is a tested accelerator for the identical tensor operation.
    limit is an integrated hazard threshold, independent from the probability readout.
    """
    assert at<stop<=256 and limit>0.
    check_view(obs,drive,at)
    prepare_mesh(m)
    c=plan(m,drive)
    base,v=static_inputs(m,c,obs,at)
    peak=initial_peak(m,obs,v)
    x=obs["x"][:,-1].contiguous()
    old,older=x,obs["x"][:,-2]
    initial=obs["first"]>at
    first=obs["first"].clone()
    last=initial
    damage=obs["damage"][:,-1].float()
    frame=at//4
    window=initial_history(m,c,obs,frame)
    mat=net.encode_prefix(material_sequence(m,obs,at),access)
    n=stop-at
    b=len(x)
    pos=x.new_empty(b,n+1,C.N,2)
    velocity=torch.empty_like(pos)
    pos[:,0],velocity[:,0]=x,v
    cum=x.new_zeros(b,n+1,C.E)
    hazard=cum[:,0]
    faults=torch.zeros(5,dtype=torch.long,device=x.device)
    residual=x.new_zeros(3)
    debug_steps=[]
    for j in range(n):
        k=at+j
        live=first>k if commit else initial
        if k%4==0:
            if j:
                token=frame_inputs(m,c,x,old,older,live,k//4)
                window=torch.cat((window[:,1:],token[:,None]),1)
                older,old=old,x
            flags=(m.time_axis[None]+k//4-15>frame).expand(b,-1)
            time=net.encode_frame(window,flags,access)
        stretch,unit=m.geometry(x)
        nodes,edges=current(m,c,x,v,k,stretch,unit,live,peak)
        if stepper is None:
            pred=net.transition(m,time,mat,base,nodes,edges,live,m.pieces(live),access)
        else:
            pred=stepper(time,mat,base,nodes,edges,live)
        stiff,dh,inc=decode(pred,stretch,peak,net.law)
        pair=(stretch*stiff*live)[...,None]*unit
        force=m.scatter(pair)
        ext=4.*(m.ref+c["eps"][:,k+1,None,None]*c["axis"]-x)-.6*v
        nxt=(v+.03*(force+ext))*(1.-.35*.03)
        residual=torch.maximum(residual,balance(x,v,force,ext,nxt))
        faults[0]+=((~live)&pair.ne(0).any(-1)).sum()
        faults[1]+=(~last&live).sum()
        faults[2]+=(live!=(first>k if commit else initial)).sum()
        # Risk beyond a hard decision is a virtual likelihood only. It cannot revive a bond.
        hazard=hazard+dh*initial
        peak=torch.maximum(peak,stretch)
        proposal=(first>k)&((hazard>=limit)|(damage+inc>=1.))
        first=torch.where(proposal,k+1,first)
        updated=torch.where(first<=k+1,1.,(damage+inc).clamp_max(1.))
        faults[3]+=(updated<damage).sum()
        faults[4]+=((first<=k+1)&(updated!=1.)).sum()
        if debug:
            debug_steps.append(dict(live=live.clone(),k=stiff.clone(),force=force.clone(),
                                    risk=dh.clone(),proposal=proposal.clone(),pair=pair.clone()))
        damage=updated
        last=live
        v=nxt
        x=x+.03*v
        pos[:,j+1],velocity[:,j+1],cum[:,j+1]=x,v,hazard
    finite=(torch.isfinite(pos).all()&torch.isfinite(velocity).all()&torch.isfinite(cum).all()
            &torch.isfinite(damage).all()&torch.isfinite(residual).all())
    return safe(dict(x=pos,v=velocity,cum=cum,first=first,residual=residual,violations=faults,
                     finite=finite,debug=debug_steps))
