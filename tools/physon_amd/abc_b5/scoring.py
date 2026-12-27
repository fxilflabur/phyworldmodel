"""Compare only deployable, causal, same-budget event policies against the original B3."""
import torch
import numpy as np
from trial import now,digest,S,SEEDS,STEPS,RECORD,save_rows,read,locked,lock,prior,inherited
from frozen import Trace,reference_forces,region,event_scores,network,align,accelerate,fingerprints,EXPECTED,PANELS
from hazard import Risk,Correction
from analysis_shared import details,records,events
import mechanics as M

GRID={"miss":(.42,.58,.72,.85),"guard":(.34,.46,.58,.73),"explicit":(1.22,1.42,1.62,1.82)}
CAP=16
MODES=("b3","ft2","explicit","miss","guard","soft","hybrid")


def models():
    return {k:v for r in details(RECORD,"b-fit") for k,v in r["weights"].items()}


def fetch(seed,mode,files):
    net=Risk()
    f=S/"models"/f"{mode}_{seed}.pt"
    assert digest(f)==files[f.name]
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True)["state"])
    return net.eval().requires_grad_(False).cuda()


class Ledger(Trace):
    def __init__(self,m,ref,at,truth):
        super().__init__(m,ref,at)
        self.labels=truth
        self.gaps=ref["x"].new_zeros(len(ref["x"]),7)

    def __call__(self,j,x,v,force,ext,nxt,st,k,live,broken):
        super().__call__(j,x,v,force,ext,nxt,st,k,live,broken)
        # This diagnostic receives the final forces, never returns anything to the predictor.
        real=self.ref["first"]>self.at+j
        strain,_=self.m.geometry(self.ref["x"][:,j])
        support=(self.labels["k"]*strain).abs()*real
        f=(st*k).abs()*live
        ghost=f*(~real)
        wrong=support*(~live)
        cost=torch.stack([q.sum(1)*.03 for q in (ghost,wrong,support,f)],1)
        self.gaps[:,:4]+=cost
        if j==127:
            self.gaps[:,4:]=torch.stack([q.sum(1) for q in (ghost,wrong,support)],1)

    def values(self,y):
        return dict(super().values(y),**dict(zip(("ghost","lost","support","predicted","end_ghost","end_lost","end_support"),self.gaps.T)))


def score(m,ref,at,y,cache,log,loc,first0):
    q=M.metrics(y,ref,first0)
    q.update(log.values(y))
    q.update(align(cache,log,loc))
    detail=event_scores(m,y,ref,loc)
    for k,v in detail.items():
        if k in ("has_event","near_count","anchor") or k.startswith(("near4_","near16_","far16_")):
            q[k]=v
    truth,est=ref["first"],y["first"]
    hit=(truth>at)&(truth<=at+128)&(est>at)&(est<=at+128)
    lag=(est.int()-truth.int())*hit
    q.update(late=(lag>0).sum(1),early=(lag<0).sum(1),time_abs=lag.abs().sum(1),time_signed=lag.sum(1))
    return q



@torch.no_grad()
def run(idx,cal=False):
    start_time=now()
    if cal:
        split="cal";offset=0;seed=idx
        rates={m+str(i):(m,l) for m,v in GRID.items() for i,l in enumerate(v)}
        rates["b3"]=("b3",0.)
        files=models()
    else:
        cfg=locked()
        seed=SEEDS[idx//len(PANELS)]
        split,offset=PANELS[idx%len(PANELS)]
        rates={m:(m,cfg["thresholds"].get(m,cfg["thresholds"]["guard"])) for m in MODES}
        files=read(RECORD/"lock.json")["weights"]
    m=M.mesh();base,limits=prior(m,seed)
    net=network(base,seed)
    ft=accelerate(base)
    learned={k:fetch(seed,k,files) for k in ("miss","guard")}
    learned.update(soft=learned["guard"],hybrid=learned["guard"])
    rows=[];elapsed=[];physical=0.;causal=False
    for at in STEPS:
        obs,u,c,p,truth,r=M.make(m,split,offset,64,at)
        h=M.drive(m,c,p,at)
        ref=M.advance_ref(m,c,r,truth,128,h)
        loc=region(m,ref,at)
        cache=reference_forces(m,ref,truth,at)
        z=M.observe(m,net,obs,u,at)
        for name,(mode,threshold) in rates.items():
            tick=now()
            use=ft if mode=="ft2" else net
            signal=M.observe(m,ft,obs,u,at) if mode=="ft2" else z
            policy=None if mode in ("b3","ft2") else Correction(m,limits[at],mode,learned.get(mode),threshold,CAP)
            log=Ledger(m,ref,at,truth)
            y=M.rollout(m,c,h,signal,use,limits[at],correct=policy,monitor=log)
            if mode=="b3" and cal and seed==101:
                quiet=Correction(m,limits[at],"disabled",learned["guard"],1.,CAP)
                intact=M.rollout(m,c,h,z,net,limits[at],correct=quiet)
                M.equal(y,intact,("x","v","first","haz","damage"));del intact
            if name in (("guard1",) if cal else ("guard","soft","hybrid")) and (cal or (offset==0 and split=="test")):
                check=Correction(m,limits[at],mode,learned[mode],threshold,CAP)
                short=M.rollout(m,c,h,z,net,limits[at],correct=check,stop=56)
                for key in ("x","v"):
                    assert torch.equal(y[key][:,:57],short[key])
                causal=True
                del short
            value=score(m,ref,at,y,cache,log,loc,obs["first"])
            value["commits"]=policy.commits if policy is not None else torch.zeros_like(value["vel"])
            assert value["commits"].max()<=CAP*32
            rows.extend(M.export(value,arm=name,seed=seed,split=split,offset=offset,origin=at//4))
            physical=max(physical,float(y["residual"].max()))
            elapsed.append([name,at,now()-tick])
            del log,y,policy
        print(split,offset,seed,at,round(now()-start_time,2),flush=True)
    return dict(**save_rows(("cal" if cal else "confirm")+"_"+str(idx),rows),wall_s=now()-start_time,
                timing=elapsed,causal=causal,physics=physical,violations=0,work_units=len(rows))


def select():
    rows=list(records(RECORD,"b-cal"))
    assert len(rows)==8*128*(1+sum(len(v) for v in GRID.values()))
    groups={}
    for arm in sorted(set(r["arm"] for r in rows)):
        q=[r for r in rows if r["arm"]==arm]
        groups[arm]=dict(events(q),**{k:float(np.mean([float(r[k]) for r in q])) for k in
                ("ghost","lost","support","vel","ke","internal_impulse","commits")})
    base=groups["b3"]
    def quality(q):
        r=groups[q]
        def ratio(k):return r[k]/base[k]
        return (.33*ratio("fn")+.24*ratio("ghost")+.25*ratio("vel")+.18*ratio("internal_impulse")
                +.35*max(0.,ratio("ke")-1.)+2.*max(0.,ratio("vel")-1.)
                +.50*max(0.,ratio("fp")-1.10)+12.*max(0.,(r["lost"]-base["lost"])/base["support"]-.005))
    selected={m:min((m+str(i) for i in range(len(v))),key=quality) for m,v in GRID.items()}
    return dict(thresholds={m:GRID[m][int(k[-1])] for m,k in selected.items()},selected=selected,
                calibration=groups,objective={name:quality(name) for name in groups})


def freeze():
    for p in ("bench","learn","fit","cal"):
        checks=list(details(RECORD,"b-"+p))
    assert len(checks)==8 and all(r["causal"] for r in checks)
    assert inherited()==EXPECTED
    cfg=dict(**select(),accelerator=fingerprints(),bootstrap=50000,rng=94220419,models=MODES,panels=PANELS,cap=CAP)
    print(cfg["thresholds"],cfg["objective"])
    print("SEAL",lock(models(),cfg))


if __name__=="__main__":freeze()
