"""Fixed-goal scoring on serial physical decisions and all matched control paths."""
import torch
from trial import now,RECORD,read,locked,save_rows,LINE,digest
from evaluate import (files,stopper,setup,actions,ARMS,PANELS,verify_action)
from online import execute,verify
from planning import model,load_atlas,hashes,risk_features
from mission import G,terms,GOALS
from grip import wide,PATHS
from bank import load
import apparatus as sim


def judge(z,pairs,choice,other):
    # All counterfactual scoring is downstream of intention and implementation.
    y=terms(z["out"])
    w,d,f=z["cost"].unbind(-1)
    assert not f.any()
    charge=.004*(w/.005+d/.007)+f
    lower=y["terminal"].amin(3)+charge[:,None]
    best=lower.amin(2)
    best16=(y["terminal"][:,:,:,:16].amin(3)+charge[:,None]).amin(2)
    n=len(w)
    index=torch.arange(n,device=w.device)[:,None]
    goals=torch.arange(G,device=w.device)[None]
    col=choice[index,goals,pairs["paired"]]
    roots=torch.tensor(PATHS,device=w.device)
    t={}
    def grade(route,actions):
        ids=actions[index,goals,route]
        values={k:v[index,goals,route,ids] for k,v in y.items()}
        total=values["terminal"]+charge[index,route]
        oracle=lower[index,goals,route]
        return dict(**values,total=total,oracle=oracle,best=best,best16=best16,regret=total-best,action_regret=total-oracle,
                    hit=(total-oracle<=1.e-7).float(),work=w[index,route],wear=d[index,route],price=charge[index,route],
                    physical=values["terminal"]-y["terminal"][index,goals,0,ids],choice=ids.float(),
                    n0=(route==0).float(),n1=((route>0)&(route<7)).float(),n2=(route>=7).float(),
                    probes=(route>0).float()+(route>=7).float(),newcmd=(ids>=16).float(),
                    action_change=(ids!=col).float(),path_change=(route!=pairs["paired"]).float(),
                    observed_effect=(ids!=choice[:,:,0]).float())
    for arm,route in pairs.items():
        t[arm]=grade(route,other.get(arm,choice))
    random=[grade(torch.full_like(col,i),choice) for i in range(7,37)]
    t["random"]={k:torch.stack([v[k] for v in random]).mean(0) for k in random[0]}
    assert set(t)==set(ARMS)
    a=pairs["roll"];b=pairs["paired"]
    assert torch.equal(roots[a,0],roots[b,0])
    assert torch.equal(t["roll"]["price"],t["mute"]["price"])
    assert torch.allclose(t["roll"]["total"]-t["none"]["total"],
                          t["roll"]["price"]+t["mute"]["physical"]+
                          (t["roll"]["terminal"]-t["mute"]["terminal"]),atol=2.e-6)
    return t


def rows(split,seed,stats,pairs):
    result=[]
    for arm,val in stats.items():
        met={k:v.mean(1) for k,v in val.items() if k!="choice"}
        grid=val["total"].view(-1,4,3,2)
        for j in range(4):met["zone"+str(j)]=grid[:,j].mean((1,2))
        for j in range(3):met["strength"+str(j)]=grid[:,:,j].mean((1,2))
        for j in range(2):met["budget"+str(j)]=grid[:,:,:,j].mean((1,2))
        for j in range(3):met["count"+str(j)]=val["probes"].view(-1,4,3,2)[:,:,j].mean((1,2))
        data=torch.stack(list(met.values()),1).cpu().tolist()
        order=pairs[arm].tolist() if arm!="random" else [[]]*len(grid)
        choices=val["choice"].long().tolist() if arm!="random" else [[]]*len(grid)
        for i,a in enumerate(data):
            result.append(dict(split=split,arm=arm,seed=seed,case=i,order=".".join(map(str,order[i])),
                               action=".".join(map(str,choices[i])),**dict(zip(met,a))))
    return result


def standard(split,n):
    if split!="widebench":return load(split,n)
    m=sim.Rig(12)
    parts=[sim.bank(m,*sim.specimens(m,split,i,16)) for i in range(0,n,16)]
    return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def run(seed,dry=False):
    start=now();cfg=setup() if dry else locked()
    table=load_atlas(hashes() if dry else cfg["atlas"])
    w=model(seed);policy=stopper(seed,files() if dry else read(RECORD/"lock.json")["weights"])
    moments=risk_features(table)
    panels={"widebench":128,"cal":256} if dry else PANELS
    out=[];examples={};audit={}
    for split,n in panels.items():
        width=12 if wide(split) else 8
        z=standard(split,n)
        live=execute(split,n,w,policy,table,moments,cfg["risk"],cfg["margin"])
        pairs,a,others,mu=actions(z,width,seed,w,table,moments,policy,cfg)
        audit[split]=verify(live,z,pairs["roll"],pairs["paired"],a,mu)
        verify_action(z,pairs["roll"],a,live)
        values=judge(z,pairs,a,others)
        assert torch.allclose(values["roll"]["choice"],live["choice"].float())
        out.extend(rows(split,seed,values,pairs))
        if not dry and seed==101 and split in ("test","both","place","width"):
            # Fixed source index 0. Show both the predicted and the observed 32-way slate.
            sel=pairs["roll"][0]
            examples[split]=dict(path=sel.tolist(),commit=pairs["paired"][0].tolist(),geo=z["geo"][0].tolist(),
                action=live["choice"][0].tolist(),readings=live["read"][:G].tolist(),
                forecast=live["pred"][:G].tolist(),prices=live["prices"][:G].tolist(),
                physical=z["out"][0,sel].tolist(),estimate=live["estimate"][:G].tolist(),truth=live["material"][:G].tolist(),
                scores={k:{m:v[m][0].tolist() for m in ("total","success","track","frac","price","choice","best")}
                    for k,v in values.items()})
        print(split,seed,round(now()-start,3),audit[split],flush=True)
        del z,live,mu,values,others
    return dict(**save_rows(("dry" if dry else "confirm")+str(seed),out),audit=audit,demo=examples,
                work_units=sum(panels.values())*G,wall_s=now()-start)


def terminal(y):
    n=len(y)//G
    target=y.new_tensor(GOALS)
    slot=target[:,0].long().repeat(n)
    ids=torch.arange(len(y),device=y.device)
    e,l,c,_=y[ids,slot].T
    f=y[:,:,2].sum(1)-c
    want=target[:,1].repeat(n)
    return .2*(e-.26*want).abs()/.07+.6*(l-want).abs()/.24+.2*(f+.35*c)/6.


@torch.no_grad()
def extra(seed):
    # Same choices on finer time steps, plus a held-out family with identical force signatures.
    cfg=locked();tick=now();tape=load_atlas(cfg["atlas"]);mom=risk_features(tape)
    w=model(seed);net=stopper(seed,files())
    checks={}
    for split in ("test","both","twins"):
        one,two=[execute(split,64,w,net,tape,mom,cfg["risk"],cfg["margin"],
                         steps=320 if alternate and split!="twins" else 160,twin=alternate and split=="twins")
                 for alternate in (False,True)]
        assert all(torch.equal(one[k],two[k]) for k in ("pair","pre","choice","read","estimate","expense"))
        delta=(terminal(one["out"])-terminal(two["out"])).abs()
        stats=(one["out"]-two["out"]).abs()
        checks[split]=dict(identical=True,terminal=float(delta.mean()),p95=float(torch.quantile(delta,.95)),
                           high=float(delta.max()),changed=float((stats[:,:,2]>0).any(1).float().mean()),
                           force=float(stats[:,:,1].mean()),n=64*G)
    return dict(checks=checks,work_units=64*G*2*3,wall_s=now()-tick)
