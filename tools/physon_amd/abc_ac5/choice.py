"""Shared A5 and A5 x C5 planner inference. Estimates and observations are separate arguments."""
import torch,numpy as np
from trial import SEEDS,LINE,RECORD,read,digest,S,now,save_rows,locked,lock,inherited
from analysis_shared import details
from planner import Plan,load_data,assemble,forward,load_plan,DEV,CAL
from goals import objective,queries,G,GOALS
from branches import KEYS,ACTIONS
from evidence import prob,analytic
from scene import JOINT

BLENDS=(0.,.25,.5,.75,1.)
UPDATES=(.25,.5,.75,1.)
ROBUST=(0.,.08,.16,.32)
PANELS=dict(test=256,both=256,width=128,notch=128,noise=128,blank=64,low=64)
BASE=("direct","fixed","prior","swap","reset","open","roll","muted","wrong","random")
MORE=("joint","prior_mix","explicit","classify","flip","averaged","joint_open","joint_muted","joint_wrong","weak","strong")
KEY= "joint" if JOINT else "roll"


def networks():
    if JOINT:
        from handoff import check
        return check("a")["weights"]
    return {k:h for row in details(RECORD,"a-fit") for k,h in row["weights"].items()}


def curve(model,branch,check=False):
    # Never pass evaluator-only dictionaries to either stage.
    x={k:branch[k] for k in ("scene","reading","pre","y")}
    public,measurements=assemble(x)
    results=[]
    for ix in torch.arange(len(x["y"])*G,device="cuda").split(512):
        h,open_cost,row,goal=forward(model,public,ix)
        observed=measurements[row]
        prediction=model.later(h,open_cost,observed)
        silence=model.later(h,open_cost,observed*0.)
        replaced=model.later(h,open_cost,measurements[(row+2)%len(x["y"])])
        if check:
            # Replace every unselected reading, independently for every possible first decision.
            for mode in range(observed.shape[1]):
                altered=torch.full_like(observed,4.2)
                altered[:,mode]=observed[:,mode]
                further=model.later(h,open_cost,altered)
                j=slice(3*mode,3*mode+3)
                assert torch.equal(further[:,j],prediction[:,j])
        results.append(torch.stack([open_cost,prediction,silence,replaced],1))
    all_scores=torch.cat(results).view(len(x["y"]),G,4,-1)
    return public[-1],all_scores


def combine(curve,mix,feedback):
    direct,all_scores=curve
    initial=direct+mix*(all_scores[:,:,0]-direct)
    continuation=initial[:,:,None]+feedback*(all_scores[:,:,1:]-all_scores[:,:,:1])
    return torch.cat((initial[:,:,None],continuation),2)


def risk(weak,strong,w,coef):
    assert weak.shape==strong.shape and w.ndim==1
    p=w[:,None,None,None]
    return p*weak+(1.-p)*strong+coef*torch.sqrt(p*(1.-p))*(weak-strong).abs()


def decide(y,mode=1,indices=None):
    # Stage 1 sees no measured motion. Stage 2 sees the selected branch's observation only.
    idx=torch.arange(y.size(3),device=y.device) if indices is None else indices
    choice=idx[y[:,:,0,idx].argmin(-1)]
    if mode==0:return choice
    first=choice//3
    pool=first[:,:,None]*3+torch.arange(3,device=y.device)
    action=y[:,:,mode].gather(2,pool).argmin(-1)
    return first*3+action


def realized(rows,a):
    return float(rows.gather(2,a[:,:,None]).mean())


def read_probability(seed,data):
    from handoff import reader
    net,info=reader(seed)
    pub=data["reader"]
    assert set(pub)=={"h","context"}
    weak=prob(net,pub,info["temperature"])
    simple=analytic(pub,info["scale"])
    return weak,simple


def fixed_choices(rows):
    # Fixed on the calibration panel and shared by all seeds. Constrain new-action evaluation separately.
    return rows.mean(0).argmin(1).tolist()


@torch.no_grad()
def calibrate(seed):
    tick=now()
    net=load_plan(seed,networks())
    result={}
    for split,n in (("dev",DEV),("cal",CAL)):
        data=load_data(split,n,seed,LINE+"-prepare")
        branches=data["branches"]
        curves={k:curve(net,v,split=="dev" and seed==101) for k,v in branches.items()}
        q=queries("cuda")
        truth=objective(data["actual"],q)
        total=truth["total"]
        point=curves["point"]
        common=dict(direct=realized(total,point[0].argmin(2)),fixed=float(total.mean(0).amin(1).mean()),
                    floor=float(total.amin(2).mean()),success=float(truth["success"].amax(2).mean()),
                    per_goal=fixed_choices(total))
        if JOINT:
            from handoff import check
            recipe=check("a")["calibration"]
            mix,feedback=recipe["mix"],recipe["feedback"]
            x={k:combine(v,mix,feedback) for k,v in curves.items()}
            weight,explicit=read_probability(seed,data)
            costs=[realized(total,decide(risk(x["weak"],x["strong"],weight,c))) for c in ROBUST]
            balance=risk(x["weak"],x["strong"],weight*0+.5,0.)
            simple=risk(x["weak"],x["strong"],explicit,0.)
            common.update(point=realized(total,decide(x["point"])),balanced=realized(total,decide(balance)),
                          explicit=realized(total,decide(simple)),risk=costs,weak=float(weight.mean()))
        else:
            grid=[[realized(total,decide(combine(point,mix,update))) for update in UPDATES] for mix in BLENDS]
            common.update(grid=grid,open=[realized(total,decide(combine(point,m,0.),0)) for m in BLENDS])
        result[split]=common
    return dict(**result,checked=True,work_units=(DEV+CAL)*2*G,wall_s=now()-tick)


def calibration():
    rows=list(details(RECORD,LINE+"-cal"))
    assert len(rows)==8
    cfg={}
    for split in ("dev","cal"):
        raw=[r[split] for r in rows]
        assert all(r["per_goal"]==raw[0]["per_goal"] for r in raw)
        cfg[split]={k:np.mean([q[k] for q in raw],0).tolist() for k in raw[0] if k!="per_goal"}
    fixed=rows[0]["cal"]["per_goal"]
    c=cfg["cal"]
    if JOINT:
        from handoff import check
        choice=check("a")["calibration"]
        return dict(summary=cfg,fixed=fixed,robust=ROBUST[int(np.argmin(c["risk"]))],
                    mix=choice["mix"],feedback=choice["feedback"],control="roll")
    i,j=np.unravel_index(np.argmin(np.asarray(c["grid"])),(len(BLENDS),len(UPDATES)))
    return dict(summary=cfg,fixed=fixed,robust=0.,mix=BLENDS[int(i)],feedback=UPDATES[int(j)],control="direct")


def selections(net,data,seed,cfg,verify=False):
    branches=data["branches"]
    predictions={k:curve(net,v,verify and k=="point") for k,v in branches.items()}
    base={k:combine(v,cfg["mix"],cfg["feedback"]) for k,v in predictions.items()}
    point=base["point"]
    a=dict(direct=predictions["point"][0].argmin(2),open=decide(point,0),roll=decide(point),
           muted=decide(point,2),wrong=decide(point,3))
    a["fixed"]=torch.tensor(cfg["fixed"],device=point.device).expand_as(a["open"])
    for k in ("prior","swap","reset"):a[k]=decide(base[k])
    assert all(torch.equal(a[k]//3,a["open"]//3) for k in ("roll","muted","wrong"))
    weights=None;used=point
    if JOINT:
        weak,explicit=read_probability(seed,data)
        low,high=base["weak"],base["strong"]
        def fuse(p,c):return risk(low,high,p,c)
        z=fuse(weak,cfg["robust"])
        used=z;weights=weak
        a.update(joint=decide(z),prior_mix=decide(fuse(weak*0.+.5,0.)),
                 explicit=decide(fuse(explicit,0.)),classify=decide(fuse((weak>.5).float(),0.)),
                 flip=decide(fuse(weak.roll(2),cfg["robust"])),averaged=decide(fuse(weak,0.)),
                 joint_open=decide(z,0),joint_muted=decide(z,2),joint_wrong=decide(z,3),
                 weak=decide(low),strong=decide(high))
        assert all(torch.equal(a[k]//3,a["joint_open"]//3) for k in ("joint","joint_muted","joint_wrong"))
    seen=torch.arange(12,device=point.device)
    new=torch.arange(12,18,device=point.device)
    special=dict(seen=decide(used,1,seen),held=decide(used,1,new),
                 held_direct=new[predictions["point"][0][:,:,new].argmin(2)])
    return a,used,weights,special
