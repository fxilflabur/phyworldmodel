"""A4 controls. Only trailing differences and actually executed first-stage observations reach the learner."""
import numpy as np
import torch, math
from trial import STEPS,SEEDS,W,S,RECORD,read,prior,save_rows,digest,locked,now,profile,PREFIX,SPLIT
import mechanics as M
from commands import CODES,compose
from fast import accelerate,fingerprints
from base3 import old
from parent import EXPECTED

BATCH=64
# 0=skip, 1/2=original, 3/4=attenuated, 5/6=amplified. No greater two-pulse impulse budget.
ACTIONS=tuple((i,j) for i in range(7) for j in range(7)
              if (i<5 and j<5) or (i>=5 and j in (0,3,4)) or (j>=5 and i in (0,3,4)))
FOUR=[ACTIONS.index((i,j)) for i in (1,2) for j in (1,2)]
assert len(ACTIONS)==37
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



def pulse_set(m,p,split,start,stage):
    n=len(p["length"]);device=m.device
    r=np.stack([np.random.default_rng([PREFIX+SPLIT[split]+i,50712,stage]).random((4,5)) for i in range(start,start+n)])
    u=torch.as_tensor(r,device=device,dtype=torch.float32)
    strength=p["push"].sum(1)*M.DT
    impulse=strength.norm(dim=1)
    base=strength/impulse[:,None]
    zero=torch.zeros_like(impulse)
    tick=torch.arange(1,129,device=device)[None].float()
    ops=[]
    for j in range(7):
        side=p["l" if j%2 else "r"]
        pos=(m.x0*side[...,None]).sum(1)/9.
        local=m.x0[None]-pos[:,None]
        if j<=2:
            factor=zero+float(j>0)
            duration=p["length"]
            patch=side.float() if j else side.float()*0
            command=p["push"] if j else p["push"]*0
            du=dv=zero;direction=base
        else:
            a,b,g,h,t=u[:,j-3].T
            factor=(.22+.27*a) if j<5 else (1.07+.38*a)
            duration=5.+(b*19).floor()
            angle=math.pi*(2.*g-1.)
            co,si=torch.cos(angle),torch.sin(angle)
            dx,dy=base.T
            direction=torch.stack([co*dx-si*dy,si*dx+co*dy],1)
            du,dv=1.64*(h-.5),1.64*(t-.5)
            patch=(1.+du[:,None]*local[:,:,0])*(1.+dv[:,None]*local[:,:,1])*side
            wave=torch.sin(math.pi*tick/(duration[:,None]+1.)).square()*(tick<=duration[:,None])
            wave=wave/wave.sum(1,keepdim=True)
            command=wave[...,None]*(direction*(factor*impulse/M.DT)[:,None])[:,None]
        info=torch.stack([zero+((-1.)**j if j else 0.),factor,impulse*factor/.2,duration/16.,du,dv,*direction.T],1)
        if not j:info=info*0
        ops.append((patch[...,None],command,info))
    return ops


def build(c,at,initial,second,onset):
    patch,u,_=initial
    patch2,v,_=second
    lag=torch.cat([torch.zeros_like(v[:,:onset]),v[:,:-onset]],1)
    return dict(mask=c["mask"],at=at,eps=c["eps"],push=u,patch=patch,pulse2=lag,second=patch2)


def continuation(h,onset):
    return {k:(v[:,onset:] if k in ("push","pulse2","eps") else v) for k,v in h.items()}


def restart(front,k):
    return dict(x=front["x"][:,-1].contiguous(),v=front["v"][:,-1].contiguous(),
                first=front["first"],damage=front["final_d"],k=k)


def observations(m,front,field,start):
    # Absolute public readings only. No no-pulse reference trajectory and no instantaneous simulator v.
    x=front["x"][:,-1]
    v=(x-front["x"][:,-5])/.12
    disp=x-start["x"]
    failed=(front["first"]>start["k"])&(front["first"]<257)
    rows=[failed.sum(1,keepdim=True)/120.]
    for loc in field.unbind(1):
        def mean(v):return (v*loc[...,None]).sum(1)/loc.sum(1,keepdim=True)
        near=loc[:,m.s]|loc[:,m.d]
        rows.extend([mean(disp)*8.,mean(v)*10.,mean(disp.abs())*8.,mean(v.abs())*10.,
                     (failed&near).sum(1,keepdim=True)/35.])
    return torch.cat(rows,1)


def groups(m,c,state,t,plans,initial,onset,count):
    items=[(j,h) for (a,j),h in plans.items() if a==initial]
    n=len(state["x"])
    for i in range(0,len(items),count):
        block=items[i:i+count]
        width=len(block)
        def cat(x):return torch.cat([x]*width)
        full={k:(cat(v) if torch.is_tensor(v) else v) for k,v in state.items()}
        controls=[continuation(h,onset) for j,h in block]
        pack=dict(mask=cat(controls[0]["mask"].expand(n,-1,-1)))
        for name in ("push","patch","pulse2","second","eps"):
            pack[name]=torch.cat([op[name] for op in controls])
        res=M.advance_ref(m,dict(axis=cat(c["axis"])),full,dict(k=cat(t["k"]),crit=cat(t["crit"])),128-onset,pack)
        for index,(j,h) in enumerate(block):
            yield j,h,{key:value[index*n:index*n+n] for key,value in res.items() if key in ("x","v","first","final_d")}
        del res


def fork_table(m,c,z,t,field,plans,at,onset,verify=False,count=1):
    out=[];signals=[];quality=0.;checked=[]
    for a in range(7):
        first=plans[(a,0)]
        front=M.advance_ref(m,c,z,t,onset,first)
        state=restart(front,at+onset)
        y0=front["x"][:,-13::4]
        signals.append(observations(m,front,field,z))
        i=a
        for j,h,tail in groups(m,c,state,t,plans,a,onset,count):
            y1=tail["x"][:,-29::4]
            if (i,j)==(0,0):
                base0=y0.clone();base1=y1.clone();basehit=tail["first"]
            def dist(x):
                d=x.norm(dim=-1)
                return ((d[:,:,None]*field[:,None]).sum(-1)/field.sum(-1)[:,None]).mean(1)
            fail=(tail["first"]>at)&(tail["first"]<=at+128)&(basehit>at+128)
            side=field[:,:,m.s]|field[:,:,m.d]
            out.append(torch.cat([dist(y0-base0),dist(y1-base1),(fail[:,None]&~side).sum(-1),fail.sum(-1,keepdim=True)],1))
            if verify:
                y=M.advance_ref(m,c,z,t,128,h)
                joined=dict(x=torch.cat((front["x"][:,:-1],tail["x"]),1),v=torch.cat((front["v"][:,:-1],tail["v"]),1),
                            first=tail["first"])
                M.equal(y,joined)
                assert torch.equal(y["final_d"],tail["final_d"])
                checked.append([i,j])
                del joined,y
            del tail
    values=torch.stack(out,1)
    assert not values[:,0].any() and len(out)==len(ACTIONS)
    return values,torch.stack(signals,1),checked


def source(m,split,start,at):
    obs,u,c,p,t,r=M.make(m,split,start,BATCH,at)
    field,context=regions(m,p,obs,u,at)
    known=plans(m,c,p,at,"clamp",split)
    onset=known["LL"]["onset"]
    pulse=[pulse_set(m,p,split,start,j) for j in (0,1)]
    cand={(i,j):build(known["LL"],at,pulse[0][i],pulse[1][j],onset) for i,j in ACTIONS}
    for key,index in zip(CODES,FOUR):
        a,b=known[key],cand[ACTIONS[index]]
        for col in ("push","pulse2","patch","second","eps"):assert torch.equal(a[col],b[col])
    terms=torch.stack([torch.cat([pulse[0][i][2],pulse[1][j][2]],1) for i,j in ACTIONS],1)
    assert float((terms[:,:,1]+terms[:,:,9]).max())<=2.
    assert all(not (v[0].squeeze(-1)*p["off"]).any() for qs in pulse for v in qs)
    public=dict(x=obs["x"][:,-1],v=(obs["x"][:,-1]-obs["x"][:,-2])/.12,k=at,
                first=obs["first"],damage=obs["damage"][:,-1].float())
    spring=dict(k=torch.full_like(t["k"],1.8),crit=torch.full_like(t["crit"],.074))
    return obs,u,c,field,context,known,onset,cand,terms,t,r,public,spring


def target_file(split,idx,stem="data"):
    return S/"cache"/f"{stem}_{split}_{idx}.pt"


@torch.no_grad()
def simulate(split,idx,verify=False):
    if split in ("test","place","width","low"):locked()
    tic=now();m=M.mesh()
    at=STEPS[idx%2];start=idx//2*BATCH
    o,u,c,f,ctx,h,on,pool,act,t,r,pub,spring=source(m,split,start,at)
    prep=now()-tic
    size=1 if verify else read(RECORD/"a-size2/size_101.json")["result"]["group"]
    ref,meas,audit=fork_table(m,c,r,t,f,pool,at,on,verify,size)
    cost=now()-tic-prep
    elastic,expected,_=fork_table(m,c,pub,spring,f,pool,at,on,count=size)
    elapsed=now()-tic
    table=dict(ref=ref,read=meas,elastic=elastic,sensor=expected,ctx=ctx,cmd=act)
    assert all(torch.isfinite(v).all() for v in table.values())
    path=target_file(split,idx)
    with path.open("xb") as stream:torch.save({k:v.cpu() for k,v in table.items()},stream)
    return dict(**dict(split=split,idx=idx,batch=BATCH,at=at,onset=on,sha=digest(path),checked=len(audit)),
                setup_s=prep,physics_s=cost,nominal_s=elapsed-cost-prep,wall_s=now()-tic,
                work_units=BATCH*len(ACTIONS)*(2+int(verify)),materials=BATCH,group=size)


@torch.no_grad()
def baseline(split,idx,verify=False):
    if split in ("test","place","width","low"):locked()
    tic=now();m=M.mesh();at=STEPS[idx%2];start=idx//2*BATCH
    obs,u,c,f,ctx,h,on,_,_,_,_,_,_=source(m,split,start,at)
    no=dict(h["LL"])
    for k in ("pulse2","push","history1","history2","second","patch"):no[k]=torch.zeros_like(no[k])
    allvalues=[]
    for seed in SEEDS[:1] if verify else SEEDS:
        base,limits=prior(m,seed);net=accelerate(old(base,seed))
        z=M.observe(m,net,obs,u,at)
        y=branch(m,c,h,z,net,limits[at],dict(access="joint"),check=verify)
        y["none"]=M.rollout(m,c,no,z,net,limits[at],access="joint")
        allvalues.append(summarize(m,y,f,at,on))
        print(split,idx,seed,round(now()-tic,3),flush=True)
    path=target_file(split,idx,"parent")
    with path.open("xb") as stream:torch.save(torch.stack(allvalues).cpu(),stream)
    return dict(split=split,idx=idx,work_units=BATCH*5*len(allvalues),sha=digest(path),exact=verify,wall_s=now()-tic)


@torch.no_grad()
def bench(seed):
    m=M.mesh();at=76
    obs,u,c,f,ctx,h,on,_,_,t,r,_,_=source(m,"bench",0,at)
    trials=[]
    for bs in (16,32,64,128):
        inputs=[]
        for j in range(4):
            _,_,ctl,q,y,prefix=M.make(m,"bench",j*128,bs,at)
            cmd=plans(m,ctl,q,at,"clamp","bench")
            inputs.append((ctl,prefix,y,cmd[CODES[j]]))
        def run(i):
            plan,z,mat,x=inputs[i]
            return M.advance_ref(m,plan,z,mat,128,x)
        perf=profile(run,bs,bs,1,3)
        print(perf,flush=True);trials.append(perf)
    return dict(trials=trials,accelerator=fingerprints(),work_units=sum(t["valid_cases"] for t in trials))
