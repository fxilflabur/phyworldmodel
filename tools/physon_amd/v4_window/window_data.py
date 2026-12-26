"""Frozen C trajectories for training only. States are kept on the leased device."""
from pathlib import Path
import torch
import os
import core32 as C
from gate32 import W,R,S,digest,read
from physics4 import (inputs,static_inputs,material_sequence,plan,prepare_mesh,frame_inputs,
                      current,initial_peak,integrate)
from transformer4 import FullTransformer,decode,FULL
from world4 import initial_history,forecast,strict
from load4 import data

FT,FS=Path(os.environ["FT"]),Path(os.environ["FS"])
FRAMES={76:(20,32,44,56),128:(33,39,47,57)}
INDEXED=("x","v","peak","hazard","damage","live","history","predicted","clock","scale","vel","eps")
ONCE=("material","initial","axis")
ANSWER=("goal_x","goal_v","raw")
SOURCE="7344a7db82f1ca6f3d94d2fcfb3d5d620d679db4935f986096394e7671b31a17"


def parent(seed,small=False):
    phase="screen" if 201<=seed<=204 else "fit"
    assert 101<=seed<=116 or phase=="screen"
    assert digest(R/"sources.json")==digest(FT/"records/sources.json")==SOURCE
    z=read(FT/f"records/{phase}/trainC_{seed}.json")["result"]
    assert z["law"]=="C" and z["access"]=="full" and z["seed"]==seed
    f=FS/f"models/{phase}_C_{seed}.pt"
    assert digest(f)==z["weights"]
    model=FullTransformer("C")
    model.load_state_dict(C.pack(f))
    return model.eval().requires_grad_(False).cuda(),z["weights"]


def local_plan(c,k):
    return dict(vel=c["vel"][:,k:k+5].clone(),scale=c["scale"][:,k:k+5].clone(),
                eps=c["eps"][:,k:k+5].clone(),clock=c["clock"][:,k//4:k//4+1].clone())


@torch.no_grad()
def trace(m,model,view,at):
    """No reference trajectory in this function. Return decision states and model anchors."""
    obs,drive=view
    c=plan(m,drive)
    base,v=static_inputs(m,c,obs,at)
    peak=initial_peak(m,obs,v)
    x=obs["x"][:,-1].contiguous()
    old,older=x,obs["x"][:,-2]
    frame=at//4
    history=initial_history(m,c,obs,frame)
    raw_material=material_sequence(m,obs,at)
    material=model.encode_prefix(raw_material)
    initial=obs["first"]>at
    first=obs["first"].clone()
    damage=obs["damage"][:,-1].float()
    cum=torch.zeros_like(damage)
    records=[]
    for k in range(at,4*max(FRAMES[at])+4):
        live=first>k
        if k%4==0:
            if k>at:
                token=frame_inputs(m,c,x,old,older,live,k//4)
                history=torch.cat((history[:,1:],token[:,None]),1)
                older,old=old,x
            flags=(m.time_axis[None]+k//4-15>frame).expand(len(x),-1)
            memory=model.encode_frame(history,flags)
        st,unit=m.geometry(x)
        node,edge=current(m,c,x,v,k,st,unit,live,peak)
        raw=model.transition(m,memory,material,base,node,edge,live,m.pieces(live))
        if k%4==0 and k//4 in FRAMES[at]:
            records.append(dict(x=x,v=v,peak=peak,hazard=cum,damage=damage,live=live,history=history,
                                predicted=flags,raw=raw,**local_plan(c,k)))
        stiff,dh,inc=decode(raw,st,peak,"C")
        x,v,_,_,_=integrate(m,c,x,v,k,st,unit,stiff,live)
        cum=cum+dh*initial
        peak=torch.maximum(peak,st)
        fresh=live&((cum>=1.)|(damage+inc>=1.))
        first=torch.where(fresh,k+1,first)
        damage=torch.where(first<=k+1,1.,(damage+inc).clamp_max(1.))
        if (k+1)%4==0 and (k+1)//4-1 in FRAMES[at]:
            records[-1].update(check_x=x,check_v=v,check_live=first>k+1)
    assert len(records)==4 and torch.isfinite(x).all() and torch.isfinite(v).all()
    return records,dict(material=raw_material,initial=base,axis=c["axis"]),first


def window(m,model,z,kind):
    """Autonomous native integration. HARD and STE use identical hard masks in forward."""
    assert kind in ("HARD","STE")
    c={key:z[key] for key in ("vel","scale","eps","clock","axis")}
    x,v=z["x"],z["v"]
    high,damage,live,cum=z["peak"],z["damage"],z["live"],z["hazard"]
    token=model.encode_frame(z["history"].float(),z["predicted"])
    material=model.encode_prefix(z["material"].float())
    base=z["initial"].float()
    origin_live=live
    gain=live.float()
    for k in range(4):
        st,u=m.geometry(x)
        node,edge=current(m,c,x,v,k,st,u,live,high)
        raw=model.transition(m,token,material,base,node,edge,live,m.pieces(live))
        if not k:
            initial_raw=raw
        stiff,dh,inc=decode(raw,st,high,"C")
        x,v,_,_,_=integrate(m,c,x,v,k,st,u,stiff,gain)
        high=torch.maximum(high,st)
        cum=cum+dh*origin_live
        live=live&~((cum>=1.)|(damage+inc>=1.))
        damage=torch.where(live,(damage+inc).clamp_max(1.),1.)
        gain=live.float()
        if kind=="STE":
            surrogate=torch.sigmoid((1.-cum)*6.)*origin_live
            gain=gain+(surrogate-surrogate.detach())
    return x,v,live,initial_raw


@torch.no_grad()
def verify_replay(m,net,d,at):
    view=inputs(d,at)
    out=forecast(m,net,*view,at,limit=1.)
    records,constants,_=trace(m,net,view,at)
    for rec,f in zip(records,FRAMES[at]):
        z={k:rec[k] for k in INDEXED}
        z.update(constants)
        i=4*f-at
        assert torch.equal(rec["x"],out["x"][:,i]) and torch.equal(rec["v"],out["v"][:,i])
        assert torch.equal(rec["live"],out["first"]>4*f)
        for kind in ("HARD","STE"):
            x,v,live,raw=window(m,net,z,kind)
            assert torch.equal(rec["raw"],raw) and torch.equal(x,rec["check_x"]) and torch.equal(v,rec["check_v"])
            assert torch.equal(x,out["x"][:,i+4]) and torch.equal(v,out["v"][:,i+4])
            assert torch.equal(live,out["first"]>(4*f+4))
    return dict(origin=at//4,n=len(d["x"]),windows=len(records),hard_exact=True,ste_exact=True)


@torch.no_grad()
def episodes(m,model,split,batches):
    strict()
    full={}
    logs=[]
    count=64*batches*2
    for i in range(batches):
        start=C.now()
        d=data(split,i*64)
        loaded=C.now()
        for at in (76,128):
            t0=C.now()
            records,static,_=trace(m,model,inputs(d,at),at)
            t1=C.now()
            # All predictions are complete before retrieving the true endpoint labels.
            for item,f in zip(records,FRAMES[at]):
                item.update(goal_x=d["x"][:,4*f+4],goal_v=d["v"][:,4*f+4])
            start_ix=2*i*64+(64 if at==128 else 0)
            span=slice(start_ix,start_ix+64)
            for key in (*ONCE,*INDEXED,*ANSWER):
                sample=static[key] if key in ONCE else records[0][key]
                if key not in full:
                    shape=(count,)+(() if key in ONCE else (4,))+sample.shape[1:]
                    dtype=torch.float16 if key in ("material","initial","history","raw") else sample.dtype
                    full[key]=torch.empty(shape,device=m.device,dtype=dtype)
                if key in ONCE:
                    full[key][span].copy_(static[key])
                else:
                    for j,z in enumerate(records):
                        full[key][span,j].copy_(z[key])
            logs.append(dict(split=split,batch=i,origin=at//4,scenes=64,load_s=loaded-start if at==76 else 0.,
                             rollout_s=t1-t0,copy_s=C.now()-t1))
            del records,static,sample,item,z
        del d
        print("TRAJECTORIES",split,i,round(C.now()-start,3),flush=True)
    return full,dict(windows=count*4,seconds=logs,bytes=sum(z.numel()*z.element_size() for z in full.values()))


def take(samples,idx):
    i,j=idx//4,idx%4
    x={k:samples[k][i] for k in ONCE}
    x.update({k:samples[k][i,j] for k in INDEXED})
    y={k:samples[k][i,j] for k in ANSWER}
    return x,y
