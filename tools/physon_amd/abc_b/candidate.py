"""Causal FT2 event calibration. No measured data beyond the split."""
import torch
from trial import now,save_rows,STEPS,prior,SEEDS,locked,RECORD
import mechanics as M

# Whether to use a recovered limit, unconfirmed risk multiplier, taper, nominal interpolation.
OPTIONS={"onset":(True,1.,0.,0.),"slow":(True,.65,0.,0.),"fast":(True,1.35,0.,0.),
         "support":(True,1.,.22,0.),"soft":(True,.65,.22,0.),
         "blend":(True,1.,0.,.30),"blend_soft":(True,.65,.15,.30),
         "risk":(False,.65,0.,0.),"risk_soft":(False,.65,.22,0.)}


def recover(m,obs,at):
    x=obs["x"]
    assert x.shape[1]==at//4+1 and (obs["first"].le(at)|obs["first"].eq(257)).all()
    stretches=torch.stack([m.geometry(a)[0] for a in x.unbind(1)],1)
    # Quadratic correction at each quarter sample. At t=0 use one-sided curvature.
    delta=stretches[:,1:]-stretches[:,:-1]
    second=delta[:,1:]-delta[:,:-1]
    curvature=torch.cat((second[:,:1],second),1)
    sample=torch.stack([stretches[:,:-1]+a*delta+.5*a*(a-1.)*curvature
                        for a in (0.,.25,.5,.75)],2).flatten(1,2)
    obsD=obs["damage"][:,-1].float()
    active=(obsD>1.e-5)&(obs["first"]==257)
    lo=torch.full_like(obsD,.046)
    hi=torch.full_like(obsD,.105)
    for _ in range(15):
        mid=(lo+hi)*.5
        expected=(sample-.55*mid[:,None]).clamp_min(0.).sum(1)*.075
        large=expected>obsD
        lo=torch.where(large,mid,lo)
        hi=torch.where(large,hi,mid)
    return active,(lo+hi)*.5


def policy(setting,evidence,limit):
    active,crit=evidence
    use,mult,taper,mix=OPTIONS[setting]
    def adjust(z,stretch,raw,k,h,inc):
        if mix:k=k*(1.-mix)+mix*2.
        if taper:
            unconfirmed=(z["haz"]/limit).clamp(0.,1.)
            k=k*(1.-taper*unconfirmed)
        h=h*mult
        if use:
            h=torch.where(active,(stretch>crit).float()*limit,h)
            inc=torch.where(active,.075*(stretch-.55*crit).clamp_min(0.),inc)
        return k,h,inc
    return adjust


def settings(m,seed,cfg):
    def selected(m,obs,u,c,state,seed):
        at=state["at"]
        label=cfg["chosen"][str(at//4)]
        return state,dict(correct=policy(label,recover(m,obs,at),cfg["limits"][str(seed)][str(at)]))
    return {"causal":selected}


@torch.no_grad()
def screen(job):
    assert 0<=job<4
    seed=101+job//2
    at=STEPS[job%2]
    m=M.mesh()
    net,limits=prior(m,seed)
    start=now()
    obs,u,c,pars,t,r=M.make(m,"cal",0,64,at)
    h=M.drive(m,c,pars,at)
    ref=M.advance_ref(m,c,r,t,128,h)
    z=M.observe(m,net,obs,u,at)
    ev=recover(m,obs,at)
    rows=[];dt=[];residual=[]
    for label in ("auto",*OPTIONS):
        f=None if label=="auto" else policy(label,ev,limits[at])
        tick=now()
        y=M.rollout(m,c,h,z,net,limits[at],correct=f)
        dt.append(now()-tick)
        residual.append(float(y["residual"].max()))
        met=M.metrics(y,ref,obs["first"])
        rows.extend(M.export(met,offset=0,seed=seed,origin=at//4,split="cal",arm=label))
        print(seed,at,label,*[float(met[q].mean()) for q in ("vel","pos","ke")],flush=True)
    return dict(**save_rows(f"cal_{job}",rows),times=dt,work_units=len(rows),physics=max(residual),
                inferred_fraction=float(ev[0].float().mean()),elapsed=now()-start)
