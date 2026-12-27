"""Force updates for dynamic 3-D graphs with inter-body compression-only contact."""
import torch
from bodies10 import (DT,STEPS,gather,ids,truth_table,public_frame,reference_response,kinetic)


@torch.no_grad()
def evolve(m,state,net=None,path="multi",factor=1,capture=False,record=False):
    if set(state)!={"x","v","category","materials","mass"}:
        raise ValueError("No labels allowed in the transition")
    assert path in ("multi","homogeneous","ghost","uncut") and factor in (1,2,4)
    dt=DT/factor
    x=state["x"]
    v=state["v"]
    mass=state["mass"]
    mat=state["materials"]
    if path=="homogeneous":
        avg=gather(mat,state["category"]).mean(1,keepdim=True)
        mat=avg.expand(-1,2,-1)
    structural,cross=ids(m,state)
    table=truth_table(mat) if net is None else net.encode(mat)
    material=gather(table,structural)
    contact=gather(table,cross)
    stiffness,damper=contact[...,2],contact[...,3]
    init=kinetic(v,mass)
    initial_p=(mass[...,None]*v).double().sum(1)
    initial_l=(mass[...,None]*torch.linalg.cross(x,v)).double().sum(1)
    norm=(mass*v.norm(dim=-1)).sum(1).clamp_min(1.)
    length=x.norm(dim=-1).amax(1)
    hit=x.new_full((len(x),),STEPS+1.)
    gap=x.new_zeros(len(x))
    impulse=x.new_zeros(len(x))
    onset=x.new_full((len(x),m.e),STEPS+1.)
    live=torch.ones_like(onset,dtype=torch.bool)
    budget=x.new_zeros(5)
    fault=torch.zeros(5,dtype=torch.long,device=m.device)
    history=None
    shots=[]
    snapshots=[x]
    velocities=[v]
    energy=[init]
    flight=[]
    # Timestep refinement keeps the constitutive memory at the original physical cadence.
    for step in range(factor*STEPS):
        a,strain,unit,op=public_frame(m,x,v,live)
        if history is None:
            history=a[:,:,None].expand(-1,-1,4,-1).contiguous()
        if step%factor==0 and step:
            history=torch.cat((history[:,:,1:],a[:,:,None]),2)
        seq=history if step%factor==0 else torch.cat((history[:,:,1:],a[:,:,None]),2)
        if net is None:
            k,crit,vis=reference_response(material,seq)
        else:
            k,crit,vis=net.response(material,seq)
        if capture and step in (0,14,22,31,40,48,56,66,77,89,102,121,144,158):
            shots.append((seq.half(),live.clone()))
        pair=((k*strain+vis*op)*live)[...,None]*unit
        internal=m.scatter(pair,m.a,m.b)
        distance,normal,relative=m.geometry(x,v,m.i,m.j)
        overlap=(1.-distance).clamp_min(0.)
        active=overlap>0.
        push=(stiffness*overlap-damper*relative).clamp_min(0.)*active
        if path=="ghost":
            push=torch.zeros_like(push)
        impact=m.scatter(-push[...,None]*normal,m.i,m.j)
        force=internal+impact
        absolute=force.norm(dim=-1).sum(1)
        # Never normalize near-zero force noise by an arbitrarily tiny signal.
        netforce=force.sum(1).norm(dim=-1)/absolute.clamp_min(1.)
        torque=torch.linalg.cross(x,force).sum(1).norm(dim=-1)/(length*absolute).clamp_min(1.)
        prev=v
        v=v+dt*force/mass[...,None]
        x=x+dt*v
        if step%factor==factor-1:
            p=(mass[...,None]*v).double().sum(1)
            l=(mass[...,None]*torch.linalg.cross(x,v)).double().sum(1)
            pm=(p-initial_p).norm(dim=-1)/norm
            am=(l-initial_l).norm(dim=-1)/(length*norm)
            defect=(kinetic(v,mass)-kinetic(prev,mass)-(.5*dt*(prev+v)*force).double().sum((1,2))).abs()/init.clamp_min(1.)
            vec=torch.stack([z.amax().float() for z in (netforce,torque,pm,am,defect)])
            budget=torch.maximum(budget,vec)
        else:
            budget[:2]=torch.maximum(budget[:2],torch.stack([netforce.amax(),torque.amax()]))
        t=(step+1)/factor
        hit=torch.where(push.gt(0.).any(1)&(hit>STEPS),t,hit)
        gap=torch.maximum(gap,overlap.amax(1))
        impulse=impulse+dt*push.sum(1)
        fail=live&(strain>crit) if path!="uncut" else torch.zeros_like(live)
        fault[0]+=((~live)&(pair!=0.).any(-1)).sum()
        fault[1]+=((~active)&(push!=0.)).sum()
        fault[2]+=(push<0).sum()
        fault[3]+=((~live)&fail).sum()
        fault[4]+=((k<=0)|(crit<=0)|(vis<0)).sum()
        onset=torch.where(fail,t,onset)
        live=live&~fail
        if (step+1)%(factor*4)==0:
            snapshots.append(x)
            velocities.append(v)
            energy.append(kinetic(v,mass))
            flight.append(torch.stack((active.float().sum(1),push.sum(1),overlap.amax(1)),1))
    pos=torch.stack(snapshots,1)
    speed=torch.stack(velocities,1)
    finite=torch.isfinite(pos).all()&torch.isfinite(speed).all()&torch.isfinite(budget).all()&torch.isfinite(impulse).all()
    if not finite or fault.any() or budget.max()>2.e-5:
        raise RuntimeError(("3D constraint",finite.item(),budget.tolist(),fault.tolist()))
    return dict(x=pos,v=speed,first=onset,hit=hit,impulse=impulse,overlap=gap,energy=torch.stack(energy,1),
                residual=budget,violations=fault,finite=True,shots=shots,contact=torch.stack(flight,1))
