"""A3 intervention and matched no-pulse comparator. Only summary forecasts are ranker inputs."""
import numpy as np
import torch
from trial import SEEDS,STEPS,now,RECORD,S,digest,read,save_rows,prior,lock,locked
import mechanics as M
from commands import CODES,compose
from fast import accelerate,fingerprints

from base3 import old
def analytic(m,c,h,r,params):
    k,crit=params
    known=dict(k=torch.full_like(r["damage"],k),crit=torch.full_like(r["damage"],crit))
    return M.advance_ref(m,c,r,known,128,h)



def plans(m,c,p,at,bg,split):
    h={key:compose(m,c,p,at,key[0]=="R",key[1]=="R",bg=="clamp",split) for key in CODES}
    p["far"]=(m.ref[:,0].abs()<2.)[None]&p["off"]
    assert not (p["l"]&p["r"]).any() and p["off"].any(1).all()
    return h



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



TRAIN=320
BATCH=64


def regions(m,p,obs,u,at):
    # Public positions and prefix only, including the actuation patch, velocity and initial gaps.
    zz=[];ctx=[]
    x=obs["x"][:,-1]
    v=(x-obs["x"][:,-2])/.12
    for key in ("l","r"):
        center=(m.x0*p[key][...,None]).sum(1)/9.
        rho=(m.x0[None]-center[:,None]).abs().amax(-1)
        field=(rho<=4)&p["off"]
        assert field.any(1).all() and not (field&(p["l"]|p["r"])).any()
        zz.append(field)
        def local(a):return (a*field[...,None]).sum(1)/field.sum(1,keepdim=True)
        cut=(field[:,m.s]|field[:,m.d])&(obs["first"]<=at)
        ctx.extend([center/39.,local(x-m.ref),local(v)*10.,cut.float().sum(1,keepdim=True)/20.])
    ctx.extend([p["push"].sum(1)*.15,u["A"].flatten(1),u["rate"][:,None]*12.,
                u["ramp"][:,None]/6.,p["length"][:,None]/16.,x.new_full((len(x),1),at/128)])
    return torch.stack(zz,1),torch.cat(ctx,1)


def summarize(m,y,field,at,onset):
    ref=y["none"];rows=[]
    for name in CODES:
        z=y[name]
        dist=(z["x"][:,4::4]-ref["x"][:,4::4]).norm(dim=-1)
        mean=(dist[:,:,None]*field[:,None]).sum(-1)/field.sum(-1)[:,None]
        # Count collateral failures only if that bond would have survived without either pulse.
        new=(z["first"]>at)&(z["first"]<=at+128)&(ref["first"]>at+128)
        side=(field[:,:,m.s]|field[:,:,m.d])
        collateral=(new[:,None]&~side).sum(-1)
        extra=new.sum(-1,keepdim=True)
        rows.append(torch.cat([mean[:,onset//4-4:onset//4].mean(1),mean[:,-8:].mean(1),
                               collateral,extra],1))
    return torch.stack(rows,1)


def file(split,start,at):
    return S/"cache"/f"{split}_{start:04}_{at}.pt"


@torch.no_grad()
def collect(split,index,audit=False):
    if split in ("test","low","width","place"):locked()
    tic=now();m=M.mesh()
    start=BATCH*(index//2)
    at=STEPS[index%2]
    obs,u,c,p,t,r=M.make(m,split,start,BATCH,at)
    field,context=regions(m,p,obs,u,at)
    h=plans(m,c,p,at,"clamp",split)
    onset=h["LL"]["onset"]
    no=dict(h["LL"])
    for k in ("pulse2","push","history1","history2","second","patch"):
        no[k]=torch.zeros_like(no[k])
    public=dict(x=obs["x"][:,-1],v=(obs["x"][:,-1]-obs["x"][:,-2])/.12,k=at,
                first=obs["first"],damage=obs["damage"][:,-1].float())
    paths=dict(h,none=no)
    y={k:compact(M.advance_ref(m,c,r,t,128,g)) for k,g in paths.items()}
    for side in "LR":assert torch.equal(y[side+"R"]["x"][:,:onset+1],y[side+"L"]["x"][:,:onset+1])
    ref=summarize(m,y,field,at,onset)
    del y
    z={k:compact(analytic(m,c,g,public,(1.8,.074))) for k,g in paths.items()}
    elastic=summarize(m,z,field,at,onset)
    del z
    prep=now()-tic
    books=dict(ref=ref,elastic=elastic,context=context)
    direct=0.;shared=0.;seeds=SEEDS[:1] if audit else SEEDS
    for seed in seeds:
        base,limits=prior(m,seed)
        for label,net,access in (("a2",old(base,seed),"joint"),("ft2",base,"base")):
            if split=="fit" and label=="ft2":continue
            net=accelerate(net)
            z=M.observe(m,net,obs,u,at)
            kw=dict(access=access)
            t0=now()
            y=branch(m,c,h,z,net,limits[at],kw)
            shared+=now()-t0
            if audit:
                t0=now()
                for key in CODES:
                    fresh=M.rollout(m,c,h[key],z,net,limits[at],**kw)
                    M.equal(y[key],fresh)
                    del fresh
                direct+=now()-t0
            y["none"]=M.rollout(m,c,no,z,net,limits[at],**kw)
            books[f"{label}{seed}"]=summarize(m,y,field,at,onset)
            del z,net,y
        print(split,start,at,seed,round(now()-tic,3),flush=True)
    assert all(torch.isfinite(x).all() for x in books.values())
    rc=dict(split=split,start=start,at=at,n=BATCH,prep_s=prep,shared_s=shared,direct_s=direct,
            work_units=BATCH*(5*(len(books)-1)+8*int(audit)),onset=onset)
    if audit:
        rc.update(parity=True,range=[torch.quantile(x.flatten(),x.new_tensor([0.,.1,.25,.5,.75,.9,1.])).tolist()
                   for x in (ref[:,:,:2].amax(-1),ref[:,:,2:4].amax(-1),ref[:,:,4],ref[:,:,6])],
                  outcomes=ref[:4].tolist(),mae={k:(v-ref).abs().mean((0,1)).tolist() for k,v in books.items() if k!="context"})
    path=file(split,start,at)
    with path.open("xb") as f:torch.save({k:v.cpu() for k,v in books.items()},f)
    return dict(rc,sha=digest(path),wall_s=now()-tic)


def get(split,n,seed):
    arr=[]
    for i in range(0,n,BATCH):
        for at in STEPS:
            obj=torch.load(file(split,i,at),map_location="cpu",weights_only=True)
            a={k:obj[k] for k in ("ref","elastic","context")}
            for tag in ("a2","ft2"):
                if tag+str(seed) in obj:a[tag]=obj[tag+str(seed)]
            arr.append(a)
    return {k:torch.stack([x[k] for x in arr]).reshape(-1,2,BATCH,*arr[0][k].shape[1:]).transpose(1,2).flatten(0,2).cuda()
            for k in arr[0]}
