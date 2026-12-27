"""A2: ordered-control rollout. Each second decision reuses one physical state at its branch point."""
import numpy as np
import torch
from trial import SEEDS,STEPS,now,RECORD,S,digest,read,save_rows,prior,lock,locked
import mechanics as M
from commands import CODES,compose
from fast import accelerate,fingerprints
from compat import collection,network,control,ARMS2
from analysis_shared import details

PANELS=[("test",64*i) for i in range(4)]+[(k,0) for k in ("place","width","low")]
BGS=("field","clamp")
ELASTIC={"field":(1.8,.08),"clamp":(1.8,.074)}

def analytic(m,c,h,r,params):
    k,crit=params
    known=dict(k=torch.full_like(r["damage"],k),crit=torch.full_like(r["damage"],crit))
    return M.advance_ref(m,c,r,known,128,h)


def first_break(m,y,at):
    times=torch.where(y["first"]>at,y["first"],257)
    t,idx=times.min(1)
    mid=.5*(m.ref[m.s[idx]]+m.ref[m.d[idx]])
    region=((mid+19.5)/10).floor()
    return torch.where(t==257,-1,region[:,0]*4+region[:,1]),t


def compare(m,p,at,ref,y,first):
    out=M.metrics(y,ref,first)
    zone,t=first_break(m,ref,at)
    guess,v=first_break(m,y,at)
    out.update(zone=zone,guess=guess,break_hit=(zone==guess)&(zone>=0),exists=zone>=0,
               time_valid=(zone>=0)&(guess>=0),when=(t.int()-v.int()).abs())
    return out



def plans(m,c,p,at,bg,split):
    h={key:compose(m,c,p,at,key[0]=="R",key[1]=="R",bg=="clamp",split) for key in CODES}
    p["far"]=(m.ref[:,0].abs()<2.)[None]&p["off"]
    assert not (p["l"]&p["r"]).any() and p["off"].any(1).all()
    return h


def score_change(pa,results,reference,start):
    def distance(x,where):
        return (x.norm(dim=-1)*where[:,None]).sum(-1)/where.sum(-1)[:,None].clamp_min(1)
    def hit(y):
        return torch.where(y>1.e-5,torch.arange(y.shape[1],device=y.device),y.shape[1]).amin(1)
    tmp=[]
    for a,b in (("LL","LR"),("RL","RR"),("LR","RL")):
        j=0 if (a,b)==("LR","RL") else start
        left=reference[a]["x"]-reference[b]["x"]
        right=results[a]["x"]-results[b]["x"]
        gap=distance((left-right)[:,j+4::4],pa["off"])
        amplitude=distance(left[:,j+4::4],pa["off"])
        response=distance(right[:,j+4::4],pa["off"])
        swap=distance((left+right)[:,j+4::4],pa["off"]).mean(1)
        ft=hit(distance(left[:,j:],pa["far"]))
        fy=hit(distance(right[:,j:],pa["far"]))
        valid=(ft<=128-j)&(fy<=128-j)
        tmp.append(dict(gap=gap,ref=amplitude,pred=response,permuted=swap,early=(ft>fy).float(),
                        delay=(fy-ft).abs().float(),arrived=valid.float(),firstgap=gap[:,0],lastgap=gap[:,-1]))
    a,b,order=tmp
    avg={k:.5*(a[k]+b[k]) for k in a}
    out={k:avg[k].mean(1) for k in ("gap","ref","pred")}
    out.update(firstgap=avg["firstgap"],lastgap=avg["lastgap"],permuted=avg["permuted"],
               arrived=avg["arrived"],early=avg["early"],
               delay=.5*(a["arrived"]*a["delay"]+b["arrived"]*b["delay"]),
               order=order["gap"].mean(1),order_ref=order["ref"].mean(1),order_swap=order["permuted"])
    curves={k:avg[k].double().mean(0).tolist() for k in ("gap","ref","pred")}
    return out,curves


def compact(y):
    return {k:y[k] for k in ("x","v","first","residual")}


def branch(m,c,h,z,net,limit,kw,check=False):
    out={}
    n=h["LL"]["onset"]
    for first in ("L","R"):
        front=M.rollout(m,c,h[first+"L"],z,net,limit,stop=n,**kw)
        for second in ("L","R"):
            name=first+second
            y=M.rollout(m,c,h[name],front["state"],net,limit,stop=128-n,**kw)
            full=dict(x=torch.cat((front["x"][:,:-1],y["x"]),1),v=torch.cat((front["v"][:,:-1],y["v"]),1),
                      first=y["first"],residual=torch.maximum(front["residual"],y["residual"]))
            if check:
                test=M.rollout(m,c,h[name],z,net,limit,checkpoint=(9,n,n+11),**kw)
                M.equal(full,test)
                M.equal(y,test,("damage","haz"))
            out[name]=full
    return out


@torch.no_grad()
def audit(seed):
    m=M.mesh()
    base,limits=prior(m,seed)
    net=accelerate(network(base,seed,"joint",collection([seed])))
    at=76
    obs,u,c,p,t,r=M.make(m,"dev",0,64,at)
    h=plans(m,c,p,at,"clamp","dev")
    cut=(m.ref[m.s,0]<0)!=(m.ref[m.d,0]<0)
    iso=dict(obs,first=obs["first"].masked_fill(cut[None],0),
             damage=obs["damage"].masked_fill(cut[None,None],1.))
    z=M.observe(m,net,iso,u,at)
    kw=control(m,obs,"joint",at,limits[at])
    y=M.rollout(m,c,h["LL"],z,net,limits[at],**kw)
    no=dict(h["LL"])
    for k in ("pulse2","push","history1","history2"):
        no[k]=torch.zeros_like(no[k])
    yy=M.rollout(m,c,no,z,net,limits[at],**kw)
    side=m.ref[:,0]>0
    for k in ("x","v"):
        assert torch.equal(y[k][:,:,side],yy[k][:,:,side])
        assert not torch.equal(y[k][:,:,~side],yy[k][:,:,~side])
    delta=float((y["x"][:,:,side]-yy["x"][:,:,side]).abs().max())
    tick=now()
    z=M.observe(m,net,obs,u,at)
    full={k:M.rollout(m,c,g,z,net,limits[at],**kw) for k,g in h.items()}
    direct=now()-tick
    tick=now()
    alternate=branch(m,c,h,z,net,limits[at],kw)
    reused=now()-tick
    for k in CODES:M.equal(alternate[k],full[k])
    n=h["LL"]["onset"]
    for side in "LR":
        for q in ("x","v"):assert torch.equal(full[side+"L"][q][:,:n+1],full[side+"R"][q][:,:n+1])
    return dict(exact=True,early_overlap=n,isolated_max=delta,cut=int(cut.sum()),direct_s=direct,
                reuse_s=reused,batch=64,work_units=640,violations=0)


@torch.no_grad()
def execute(job,dev=False,demo=False):
    if dev:
        assert job in (0,1)
        split,offset="dev",0
        at,bg=STEPS[job],BGS[1-job]
        seeds=SEEDS[:2]
        files=collection(seeds)
    else:
        cfg=locked()
        assert cfg["accelerator"]==fingerprints()
        files=read(RECORD/"lock.json")["weights"]
        seeds=SEEDS
        if demo:
            split,offset,at,bg="dev",0,76,"clamp"
        else:
            split,offset=PANELS[job//4]
            at,bg=STEPS[job%2],BGS[(job//2)%2]
    start=now()
    m=M.mesh()
    obs,u,c,p,t,r=M.make(m,split,offset,64,at)
    h=plans(m,c,p,at,bg,split)
    onset=h["LL"]["onset"]
    ref={k:compact(M.advance_ref(m,c,r,t,128,g)) for k,g in h.items()}
    for side in "LR":assert torch.equal(ref[side+"R"]["x"][:,:onset+1],ref[side+"L"]["x"][:,:onset+1])
    public=dict(x=obs["x"][:,-1],v=(obs["x"][:,-1]-obs["x"][:,-2])/.12,k=at,
                first=obs["first"],damage=obs["damage"][:,-1].float())
    if demo:
        base,limits=prior(m,101)
        net=accelerate(network(base,101,"joint",files))
        z=M.observe(m,net,obs,u,at)
        y=branch(m,c,h,z,net,limits[at],control(m,obs,"joint",at,limits[at]),True)
        out=dict(ref=m.ref.cpu().numpy(),src=m.s.cpu().numpy(),dst=m.d.cpu().numpy())
        chosen=2
        for k in CODES:
            for label,v in (("act",y),("truth",ref)):
                out[label+"_"+k+"_x"]=v[k]["x"][chosen,::4].cpu().numpy()
                out[label+"_"+k+"_first"]=v[k]["first"][chosen].cpu().numpy()
        for f in ("l","r"):out[f+"_patch"]=p[f][chosen].cpu().numpy()
        path=S/"stats"/"fourway.npz"
        with path.open("xb") as f:np.savez_compressed(f,**out)
        return dict(sha=digest(path),source=chosen,work_units=512,reference_units=256,verified=True,frames=33,
                    seed=101,at=at,onset=onset,width=int(p["length"][chosen]),checkpoint=[9,onset,onset+11])
    prep=now()-start
    outputs=[];curves=[];clock=[];physics=[float(z["residual"].max()) for z in ref.values()]
    def collect(name,seed,y,tic):
        dt=now()-tic
        met,curve=score_change(p,y,ref,onset)
        curves.append(dict(arm=name,seed=seed,**curve))
        detail=[]
        for k in CODES:
            v=y[k]
            scores=compare(m,at,ref[k],v,obs["first"])
            detail.append(scores)
            physics.append(float(v["residual"].max()))
        for key in ("pos","vel","mean_pos","mean_vel","ke","signed_ke","tp","fp","fn","exists","break_hit"):
            a=sum(z[key].float() for z in detail)
            met[key]=a if key in ("tp","fp","fn") else a*.25
        for key in ("tp","fp","fn"):
            met["null_"+key]=sum(z[key].float()*(~z["exists"]) for z in detail)
        met["null_fp_traces"]=sum((~z["exists"])&(z["fp"]>0) for z in detail)
        met["null_n"]=sum((~z["exists"]).int() for z in detail)
        for k,scores in zip(CODES,detail):
            for col in ("pos","vel","tp","fp","fn"):met[k+"_"+col]=scores[col]
        outputs.extend(M.export(met,arm=name,seed=seed,split=split,offset=offset,origin=at//4,bg=bg))
        clock.append(dict(arm=name,seed=seed,wall_s=dt,score_s=now()-tic,n=256))
    for name,coef in (("external",(0.,.071725)),("elastic",ELASTIC[bg])):
        tic=now()
        y={k:compact(analytic(m,c,g,public,coef)) for k,g in h.items()}
        collect(name,0,y,tic)
    for seed in seeds:
        base,limits=prior(m,seed)
        shift=(seed+job)%len(ARMS2)
        for name in ARMS2[shift:]+ARMS2[:shift]:
            net=accelerate(network(base,seed,name,files))
            kw=control(m,obs,name,at,limits[at])
            tic=now()
            z=M.observe(m,net,obs,u,at)
            y=branch(m,c,h,z,net,limits[at],kw)
            collect(name,seed,y,tic)
            del net,y,z
        print(job,split,at,bg,seed,round(now()-start,2),flush=True)
    label="dev" if dev else "confirm"
    return dict(**save_rows(label+"_"+str(job),outputs),work_units=len(outputs)*4,reference_units=256,offset=offset,
                split=split,bg=bg,origin=at//4,onset=onset,physics=max(physics),violations=0,
                compute_steps=64*(2*4*128+len(seeds)*len(ARMS2)*(4*128-2*onset)),timing=clock,curves=curves,
                prep=prep,wall_s=now()-start)


def freeze():
    for phase in ("a-traincheck","a-fitdev","a-parity","a-fit","a-graph","a-probe","a-audit","a-dev"):
        jobs=list(details(RECORD,phase))
        if phase=="a-parity":assert all(j["exact"] and j["accelerator"]==fingerprints() for j in jobs)
        if phase=="a-audit":assert all(j["exact"] and not j["isolated_max"] for j in jobs)
    cfg=dict(rng=51198623,bootstrap=50000,panels=PANELS,models=ARMS2,batch=64,accelerator=fingerprints(),elastic=ELASTIC)
    print("SEAL",lock(collection(SEEDS),cfg))


if __name__=="__main__":freeze()
