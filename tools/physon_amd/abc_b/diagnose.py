"""B: independent attribution and discrete work ledger. No observers in the loop."""
import torch
import numpy as np
import mechanics as M
from trial import STEPS,SEEDS,RECORD,S,locked,save_rows,now,prior,read,utc

CODES=tuple(f"{k:03b}" for k in range(8))
LAGS=(1,2,4,8,16)


class Work:
    def __init__(self,m,ref,at,record=False):
        self.m,self.ref,self.at=m,ref,at
        self.terms=ref["x"].new_zeros(len(ref["x"]),9)
        self.clean=record
        self.kprev=None
        self.peak=ref["x"].new_zeros(2)

    def __call__(self,j,x,v,force,ext,vn,stretch,stiff,live,broken):
        m=self.m
        dt=M.DT
        # Unit mass, discrete increments split in the engine's order.
        mid=.5*(v+vn)
        a=dt*force
        b=dt*(ext+.6*v)
        c=dt*(-.6*v)
        d=(-.35*dt)*(v+dt*(force+ext))
        def inner(du):
            return (mid*du).sum((1,2))/m.n
        internal,drive,drag,damping=map(inner,(a,b,c,d))
        delta=.5*(vn-v).mul(vn+v).sum((1,2))/m.n
        residual=(internal+drive+drag+damping-delta).abs()
        xnext=x+dt*vn
        sn=m.geometry(xnext)[0]
        U=.5*m.rest*stretch.square()*live
        U1=.5*m.rest*sn.square()*live
        geom=((U1-U)*stiff).sum(1)/m.n
        stiffness=torch.zeros_like(geom) if self.kprev is None else (U*(stiff-self.kprev)).sum(1)/m.n
        removed=(U1*stiff*broken).sum(1)/m.n if not self.clean else torch.zeros_like(geom)
        # Discrete work + fixed-k potential change is not forced to vanish.
        discrete=internal+geom
        self.terms+=torch.stack((internal,drive,drag,damping,delta,geom,stiffness,removed,discrete),1)
        if not j:self.initial_U=(U*stiff).sum(1)/m.n
        self.last_U=(U1*stiff).sum(1)/m.n-removed
        self.kprev=stiff
        self.peak[0]=torch.maximum(self.peak[0],residual.max())
        self.peak[1]=torch.maximum(self.peak[1],((mid*(a+b+c+d)-(vn-v)*mid).abs().amax()))

    def values(self,y):
        labels=("internal","drive","drag","damping","dK","dU_geom","dU_k","removed_U","discrete")
        out=dict(zip(labels,self.terms.unbind(1)))
        total=sum(out[k] for k in labels[:4])
        dk=.5*(y["v"][:,-1].square()-y["v"][:,0].square()).sum((1,2))/self.m.n
        out["work_gap"]=(dk.double()-total.double()).abs()
        out["potential_gap"]=(self.last_U-self.initial_U-out["dU_geom"]-out["dU_k"]+out["removed_U"]).abs()
        assert max(float(self.peak[0]),float(out["work_gap"].max()),float(out["potential_gap"].max()))<2.e-6
        return out


def region(m,ref,at):
    # Only the scorer uses the reference break. Censored events never count as hits.
    first=ref["first"]
    times=torch.where(first>at,first,257).amin(1)
    mask=(first==times[:,None])&(first<=at+128)
    endpoints=m.sum_to_nodes(mask.float())>0
    near=endpoints|(endpoints[:,m.neighbors4]&m.slot_ok).any(2)
    frame=((times-at+3)//4).long()
    valid=(times<=at+128)
    return frame,valid,near


def event_scores(m,y,ref,loc):
    f,event,near=loc
    out={"has_event":event,"anchor":torch.where(event,f,-1),"near_count":near.sum(1)}
    row=torch.arange(len(f),device=m.device)
    def pick(a,index):
        return a[row,index.clamp(0,128)]
    v,rt=y["v"],ref["v"]
    def mean(u,mask):return (u*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    for lag in LAGS:
        when=4*(f+lag)
        valid=event&(when<=128)
        out["valid_"+str(lag)]=valid
        av,bv=pick(v,when),pick(rt,when)
        sp,sr=av.norm(dim=2),bv.norm(dim=2)
        vel=(av-bv).norm(dim=2)
        diff=(sp-sr).abs()
        # Net impulse on the unit mass, with external and damping increments included.
        impulse=(av-pick(v,4*f)-bv+pick(rt,4*f)).norm(dim=2)
        ek=(.5*(sp.square()-sr.square())).abs()
        cos=((av*bv).sum(2)/(sp*sr).clamp_min(1e-20)).clamp(-1.,1.)
        for group,sel in (("near",near),("far",~near)):
            sel=sel&valid[:,None]
            ok=sel&(sp>1.e-7)&(sr>1.e-7)
            prefix=group+str(lag)+"_"
            out[prefix+"valid"]=sel.any(1)
            out[prefix+"angles"]=ok.sum(1)
            out[prefix+"zero"]=(sel&~ok).sum(1)
            out[prefix+"cos"]=mean(cos,ok)
            for k,u in (("v",vel),("speed",diff),("imp",impulse),("ke",ek)):
                out[prefix+k]=mean(u,sel)
    idx=(4*f[:,None]+torch.arange(17,device=m.device)[None]*4).clamp(0,128)
    for group,sel in (("near",near),("far",~near)):
        def peak(w):
            return mean(w[row[:,None],idx].norm(dim=-1),sel[:,None]).argmax(1)
        out[group+"_phase"]=torch.where(out[group+"16_valid"],(peak(v)-peak(rt)).abs(),0)
    return out


@torch.no_grad()
def run_block(m,net,limits,seed,split,start,n,at,*,candidate=None,factors=True):
    begin=now()
    obs,u,c,params,t,r=M.make(m,split,start,n,at)
    h=M.drive(m,c,params,at)
    ref=M.advance_ref(m,c,r,t,128,h)
    state=M.observe(m,net,obs,u,at)
    loc=region(m,ref,at)
    prep=now()-begin
    output=[];times=[];errors=[float(ref["residual"].max())]
    maximum=0.
    baseline=None
    arms=["auto","record"]+list(CODES) if factors else ["auto"]
    if candidate is not None:arms+=list(candidate)
    for name in arms:
        fixed=name in CODES
        recording=name=="record"
        work=Work(m,ref,at,recording)
        st=dict(state)
        if fixed:
            if name[0]=="1":st["v"]=r["v"]
            settings=dict(schedule=ref["first"] if name[1]=="1" else baseline["first"],
                          oracle_k=t["k"] if name[2]=="1" else None)
        elif name in ("record","auto"):settings=dict(record=recording)
        else:
            # Explicitly pass no reference or hidden fields to the candidate.
            st,settings=candidate[name](m,obs,u,c,st,seed)
        tick=now()
        y=M.rollout(m,c,h,st,net,limits[at],monitor=work,**settings)
        elapsed=now()-tick
        if name=="auto":baseline=y
        if name=="000":M.equal(y,baseline,("x","v","first","haz"))
        if name=="111":M.equal(y,ref)
        values=M.metrics(y,ref,obs["first"])
        values.update(work.values(y))
        values.update(event_scores(m,y,ref,loc))
        maximum=max(maximum,float(work.peak.max()))
        errors.append(float(y["residual"].max()))
        output.extend(M.export(values,seed=seed,split=split,offset=start,origin=at//4,arm=name))
        times.append(dict(name=name,n=n,steps=128,wall_s=elapsed,post_s=now()-tick-elapsed))
    return output,dict(seed=seed,split=split,start=start,origin=at//4,n=n,prep=prep,runs=times,
                       physics=max(errors),work_residual=maximum,replay=factors,violations=0)


def experiment(job,mode,bs=32):
    m=M.mesh()
    candidate=None
    if mode=="diag":
        seed=101+job//2
        assert seed in (101,102)
        subsets=[("dev",job%2*32,32)]
        factors=True
    else:
        from candidate import settings
        cfg=locked()
        seed=SEEDS[job//5]
        sub=job%5
        subsets=[("test",sub*64,64)] if sub<4 else [("low",0,64)]
        candidate=settings(m,seed,cfg)
        bs=cfg["batch"]
        factors=sub<4
    net,limits=prior(m,seed)
    results=[];timings=[]
    t=now()
    for split,offset,num in subsets:
        for start in range(offset,offset+num,bs):
            for at in STEPS:
                rows,stats=run_block(m,net,limits,seed,split,start,min(bs,offset+num-start),at,
                                     candidate=candidate,factors=factors)
                results.extend(rows)
                timings.append(stats)
                print("B",mode,seed,split,start,at,stats["n"],len(rows),round(now()-t,2),flush=True)
    return dict(**save_rows(f"{mode}_{job}",results),timings=timings,work_units=len(results),
                physics=max(x["physics"] for x in timings),elapsed=now()-t)
