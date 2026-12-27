"""A: same prefix, control intervention only after fork. Scoring in a separate function."""
import numpy as np
import torch
import mechanics as M
from trial import now,prior,save_rows,STEPS,SEEDS,RECORD,read,dump,locked,digest

ACTIONS=("load","unload","left","right")
BACKGROUNDS=("field","clamp")
# Choices fit only on development sources. Prefix velocity and past breaks are identical to FT2.
GRID={"none":(0.,.071725), "fixed":(2.,.071725),
      **{f"fit{i}{j}":(k,c) for i,k in enumerate((1.8,2.,2.2)) for j,c in enumerate((.062,.068,.074,.080))}}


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


def response(p,ref,y,reverse=False,curve=False):
    off=p["off"]
    def avg(v,mask):
        return (v.norm(dim=-1)*mask[:,None]).sum(-1)/mask.sum(-1)[:,None].clamp_min(1)
    target=ref["left"]["x"]-ref["right"]["x"]
    pred=y["left"]["x"]-y["right"]["x"]
    if reverse:pred=-pred
    err=avg(pred[:,4::4]-target[:,4::4],off)
    amp=avg(target[:,4::4],off)
    def arrival(v):
        return torch.where(v>1e-5,torch.arange(129,device=v.device),129).amin(1)
    # A fixed central band is separated from both possible force patches.
    distant=p["far"]
    a=arrival(avg(target,distant))
    b=arrival(avg(pred,distant))
    normal=amp.mean(1)
    ok=normal>1.e-6
    score=dict(response=err.mean(1),amplitude=normal,valid=ok,
               normalized=torch.where(ok,err.mean(1)/normal.clamp_min(1e-12),0.),
               arrived=a<=128,arrival_miss=(a<=128)&(b>128),arrival_fp=(a>128)&(b<=128),
               arrival_diff=(a-b).abs(),arrival_ok=(a<=128)&(b<=128))
    if curve:
        score.update({"err"+str(j+1):err[:,j] for j in range(32)})
        score.update({"amp"+str(j+1):amp[:,j] for j in range(32)})
        mag=avg(pred[:,4::4],off)
        score.update({"mag"+str(j+1):mag[:,j] for j in range(32)})
    return score


def fixture(m,p):
    p["far"]=(m.ref[:,0].abs()<=1.5)[None]&p["off"]
    assert p["far"].any(1).all() and not (p["l"]&p["r"]).any() and (p["l"].sum(1)==9).all() and (p["r"].sum(1)==9).all()


@torch.no_grad()
def sweep(job):
    m=M.mesh()
    at=STEPS[job%2]
    bg=BACKGROUNDS[job//2]
    obs,u,c,p,t,r=M.make(m,"dev",0,64,at)
    fixture(m,p)
    hs={a:M.drive(m,c,p,at,a,bg=="clamp") for a in ("left","right")}
    ref={a:M.advance_ref(m,c,r,t,128,h) for a,h in hs.items()}
    public=dict(x=obs["x"][:,-1],v=(obs["x"][:,-1]-obs["x"][:,-2])/.12,
                k=at,first=obs["first"],damage=obs["damage"][:,-1].float())
    results=[]
    for model,pars in GRID.items():
        y={a:analytic(m,c,h,public,pars) for a,h in hs.items()}
        res=response(p,ref,y)
        results.extend(M.export(res,split="dev",origin=at//4,arm=model,bg=bg,offset=0))
        print(bg,at,model,round(float(res["response"].mean()),8),float(res["amplitude"].mean()),flush=True)
    return dict(**save_rows(f"grid_{job}",results),work_units=64*2*(len(GRID)+1))


@torch.no_grad()
def isolation(seed,other=None):
    m=M.mesh()
    net,limits=prior(m,seed)
    at=76
    obs,u,c,p,t,r=M.make(m,"dev",0,8,at)
    # Cut all cross-midline material paths from frame zero.
    cross=(m.ref[m.s,0]<0)!=(m.ref[m.d,0]<0)
    iso=dict(obs,first=obs["first"].masked_fill(cross[None],0),
             damage=obs["damage"].masked_fill(cross[None,None],1.))
    z=M.observe(m,net,iso,u,at)
    left=M.drive(m,c,p,at,"left",True)
    null=M.drive(m,c,p,at,"load",True)
    cutref=dict(r,first=iso["first"],damage=iso["damage"][:,-1].float())
    idx=m.ref[:,0]>0
    def gap(a,b):
        assert not torch.equal(a["x"][:,:,~idx],b["x"][:,:,~idx])
        assert torch.equal(a["x"][:,:,idx],b["x"][:,:,idx])
        assert torch.equal(a["v"][:,:,idx],b["v"][:,:,idx])
        return float((a["x"][:,:,idx]-b["x"][:,:,idx]).abs().max())
    def check(net,access):
        start=M.observe(m,net,iso,u,at)
        a,b=[M.rollout(m,c,g,start,net,limits[at],access=access) for g in (left,null)]
        return gap(a,b)
    reference=gap(*[M.advance_ref(m,c,cutref,t,128,g) for g in (left,null)])
    frozen=check(net,"base")
    trained=check(other,"act") if other is not None else None
    # Reference dependency cone, using only live neighbours at the split.
    true=[M.advance_ref(m,c,r,t,128,g) for g in (left,null)]
    base=M.observe(m,net,obs,u,at)
    model=[M.rollout(m,c,g,base,net,limits[at]) for g in (left,null)]
    reached=p["l"]
    live=(obs["first"]>at)[:,m.safe_inc]&m.slot_ok
    early=[[],[]]
    for j in range(1,129):
        for key,pair in enumerate((true,model)):
            delta=(pair[0]["x"][:,j]-pair[1]["x"][:,j]).norm(dim=-1)
            early[key].append(torch.where(reached,0.,delta).amax())
        reached=reached|(live&reached[:,m.neighbors4]).any(-1)
    mx=[float(torch.stack(a).amax()) for a in early]
    assert mx[0]==0.
    return dict(cut=int(cross.sum()),ref_gap=reference,ft2_gap=frozen,trained_gap=trained,
                cone_max=mx,sources=8,work_units=8*(10 if other is not None else 8))
