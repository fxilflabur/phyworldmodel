"""J4. Real outcomes never cross into encoded features. Explicit intervention paths for controls."""
import torch
import numpy as np
from trial import RECORD,SEEDS,S,read,digest,now,locked,lock,save_rows
from analysis_shared import details
from grip import wide,PATHS
from bank import load
from mission import G,GOALS,requests,terms,valuation,real_costs
from atlas import load_atlas,hashes
from belief import old
from perception import predict
from planning import model,risk_features,estimate_rows,consequences,risk_score,summarize,by_slate,chosen,shared
from stopper import Stopper,propose,update
from online import execute,verify

MARGINS=(0.,.001,.003,.006)
PANELS=dict(test=256,both=256,place=128,notch=128,width=128,novel=128,noise=128)
CONTROLS=("none","fixed","goal2","goal","pre","pre2","random")
ARMS=CONTROLS+("roll","one","two","paired","mute","wrong","point","mean","legacy","same16","kernel")


def files():
    results={k:h for x in details(RECORD,"j-fit") for k,h in x["weights"].items()}
    assert len(results)==8
    return results


def stopper(seed,weights):
    path=S/"models"/f"stop_{seed}.pt"
    assert digest(path)==weights[path.name]
    net=Stopper()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"],strict=True)
    return net.eval().cuda().requires_grad_(False)


def query(w,tape,moments,z,width,q):
    n=len(z["geo"])
    est,s,k=estimate_rows(w,tape,z,width)
    terms=consequences(est,k,moments)
    cost=risk_score(terms,q)
    choice=by_slate(cost.argmin(2),n)
    mean=by_slate(risk_score(terms,(0.,0.)).argmin(2),n)
    small=by_slate(cost[:,:,:16].argmin(2),n)
    summary=by_slate(summarize(est,terms,cost),n)[:,:,:7]
    sig=s.view(n,37,2,22)[:,:7,0]
    feat=torch.cat((summary,sig[:,None].expand(-1,G,-1,-1)),3)
    return feat,choice,mean,small,est["mean"].view(n,37,4,2)


def routing(policy,geo,feat):
    n=len(geo);idx=torch.arange(n*G,device=geo.device)
    expanded=geo.repeat_interleave(G,0);goal=requests(geo.device).repeat(n,1)
    x=feat.flatten(0,1)
    q=policy.initial(expanded,goal,x[:,0])
    def decide(level,force=False):
        pre,first=propose(q,level,force)
        h=policy.conditional(expanded,goal,x[idx,first+1],first.clamp_min(0))
        active=update(first,h,level,force)
        return pre.view(n,G),active.view(n,G)
    return decide,1+q[:,:6].argmax(-1).view(n,G)


def take(x,route):
    return x.gather(2,route[:,:,None]).squeeze(-1)


@torch.no_grad()
def calibrate(seed):
    tic=now()
    tape=load_atlas(hashes())
    costs=risk_features(tape)
    w=model(seed);policy=stopper(seed,files())
    q,grid=chosen()
    reports={}
    for split,n in (("jointdev",128),("cal",256)):
        z=load(split,n)
        feat,a,_,_,mean=query(w,tape,costs,z,8,q)
        decide,single=routing(policy,z["geo"],feat)
        live=execute(split,n,w,policy,tape,costs,q,0.)
        pre,roll=decide(0.)
        check=verify(live,z,roll,pre,a,mean)
        cost=real_costs(z)
        actual=cost.gather(3,a[...,None]).squeeze(3)
        force,forced=decide(0.,True)
        values=[]
        for margin in MARGINS:
            base,active=decide(margin)
            values.append([float(take(actual,r).mean()) for r in (base,active)])
        reports[split]=dict(average=actual.mean(0).tolist(),policy=values,none=float(actual[:,:,0].mean()),
                            pre2=float(take(actual,force).mean()),two=float(take(actual,forced).mean()),
                            one=float(take(actual,single).mean()),random=float(actual[:,:,7:].mean()),
                            floor=float(cost.flatten(2).amin(2).mean()),audit=check)
    return dict(**reports,wall_s=now()-tic,work_units=(256+128)*G)


def setup():
    rows=list(details(RECORD,"j-cal"))
    assert len(rows)==8
    q,grid=chosen()
    est=np.mean([j["cal"]["average"] for j in rows],0)
    fixed=int(est[:,7:].mean(0).argmin())+7
    goal2=est[:,7:].argmin(1)+7
    goal=est.argmin(1)
    choices=np.mean([r["cal"]["policy"] for r in rows],axis=0)
    arg=int(choices[:,1].argmin())
    upfront=int(choices[:,0].argmin())
    output={}
    for split in ("jointdev","cal"):
        a=np.mean([j[split]["average"] for j in rows],0)
        b=np.mean([j[split]["policy"] for j in rows],0)
        meta={k:float(np.mean([r[split][k] for r in rows])) for k in ("none","pre2","two","one","random","floor")}
        meta.update(fixed=float(a[:,fixed].mean()),goal=float(a[np.arange(G),goal].mean()),
                    goal2=float(a[np.arange(G),goal2].mean()),pre=float(b[upfront,0]),
                    paired=float(b[arg,0]),roll=float(b[arg,1]))
        output[split]=meta
    return dict(fixed=fixed,goal=goal.tolist(),goal2=goal2.tolist(),margin=MARGINS[arg],pre_margin=MARGINS[upfront],
                control=min(CONTROLS,key=output["cal"].get),calibration=output,risk=q,grid=grid)


def verify_action(z,pair,choice,live):
    row=torch.arange(len(pair),device=pair.device)[:,None]
    terminal=take(choice,pair)
    physical=z["out"][row,pair,terminal]
    assert torch.allclose(physical,live["out"].view(*pair.shape,4,4),atol=1.e-5,rtol=0.)


def actions(z,width,seed,w,tape,costs,plan,cfg):
    n=len(z["geo"])
    q=cfg["risk"]
    feat,action,mean,small,material=query(w,tape,costs,z,width,q)
    decide,one=routing(plan,z["geo"],feat)
    paired,active=decide(cfg["margin"])
    pre,_=decide(cfg["pre_margin"])
    forced,adapted=decide(0.,True)
    lift=lambda key:torch.tensor(cfg[key],device="cuda").expand(n,G)
    pairs=dict(roll=active,none=active*0,one=one,pre=pre,paired=paired,pre2=forced,two=adapted,
               fixed=torch.full_like(active,cfg["fixed"]),goal=lift("goal"),goal2=lift("goal2"))
    # Fixed realized path for every feedback/uncertainty ablation.
    pairs.update({k:active for k in ("wrong","mute","mean","point","legacy","same16","kernel")})
    alternate={}
    wrong=dict(z,read=z["read"].roll(1,0))
    alternate["wrong"]=query(w,tape,costs,wrong,width,q)[1]
    alternate["mute"]=action[:,:,:1].expand_as(action)
    for label in ("kernel","point"):
        bank=w if label=="kernel" else model(seed,"point")
        state=estimate_rows(bank,tape,z,width,label)[0]
        choices=terms(state["y"].view(n,37,32,4,4))["terminal"].argmin(3)
        alternate[label]=choices
    alternate["mean"]=mean;alternate["same16"]=small
    old_pred=predict(old(seed),z["geo"],width,z["read"])[1]
    alternate["legacy"]=terms(old_pred)["terminal"].argmin(3)
    return pairs,action,alternate,material
