"""Frozen-panel evaluation. Only real executed payoffs enter the endpoint comparison."""
import torch
import numpy as np
from bank import load,path as bank_path
from trial import (LINE,SEEDS,S,RECORD,read,digest,save_rows,lock,locked,now,inherited)
from analysis_shared import details
from perception import World,fetch,predict,PATHS
from policy import Probe,files,parents,routes,requests,JOINT
from live import online,verify
if JOINT:import mission

PANELS={"test":256,"both":256,"low":128,"place":128,"width":128}
PRIMARY="total" if JOINT else "error"
CONTROLS=("random","fixed","pre")+(("per_goal",) if JOINT else ())
ARMS=("active","none","one","silent","wrong")+CONTROLS+(("material",) if JOINT else ())


class Inference:
    """Fix the matrix shape, including for serial execution. Padded rows never enter scoring."""
    def __init__(self,net):
        self.net=net

    def __call__(self,g,s):
        rows=[]
        for x,y in zip(g.split(1024),s.split(1024)):
            b=len(x)
            if b<1024:
                x=torch.nn.functional.pad(x,(0,0,0,1024-b))
                y=torch.nn.functional.pad(y,(0,0,0,0,0,1024-b))
            rows.append(tuple(v[:b] for v in self.net(x.contiguous(),y.contiguous())))
        return tuple(torch.cat(block) for block in zip(*rows))


def modules(seed,manifest):
    prior=parents() if JOINT else manifest
    world=fetch(World(),"world",seed,prior)
    probe=fetch(Probe(),"probe",seed,prior)
    plan=fetch(Probe(),"goal",seed,manifest,local=True) if JOINT else probe
    return Inference(world),probe,plan


def measure(z,p,y):
    material=(p-z["param"]).abs().mean(2)
    err=(y-z["out"]).abs().mean((2,3))
    data=dict(k=material[:,:,0],critical=material[:,:,1],error=material.mean(-1),
              reaction=err[:,:,1],early=err[:,:,0],failure=err[:,:,2],motion=err[:,:,3],
              work=z["cost"][:,:,0],wear=z["cost"][:,:,1],broken=z["cost"][:,:,2])
    k=len(mission.GOALS) if JOINT else 1
    val={x:v[:,None].expand(-1,k,-1) for x,v in data.items()}
    if JOINT:
        executed=mission.executed(z,y)
        val.update(executed)
        val["changed_action"]=(executed["action"]!=executed["action"][:,:,:1]).float()
        # Holding the terminal action fixed isolates the physical intervention of probing.
        base=mission.terms(z["out"][:,:1])["terminal"].squeeze(2)
        val["physical_effect"]=executed["terminal"]-base.gather(2,executed["action"])
        val["physical_abs"]=val["physical_effect"].abs()
    return val


def by_path(values,route):
    return {k:t.float().gather(2,route[:,:,None]).squeeze(2) for k,t in values.items()}


def against(z,p,y,route):
    # Replace the feedback but execute on the original measured specimen, including wear.
    return by_path(measure(z,p,y),route)


def output(seed,split,select,pairs,pre,active):
    metrics=[]
    n,k=active.shape
    for arm,q in select.items():
        a=pairs.get(arm)
        if a is not None:
            q["switch"]=(a!=pre).float()
            q["same_active"]=(a==active).float()
        else:
            q["switch"]=q["same_active"]=torch.full_like(active,1./30,dtype=torch.float32)
            q["switch"]=1.-q["switch"]
        if JOINT:
            q["vs_pre_action"]=(q["action"]!=select["pre"]["action"]).float()
            if arm=="random":q["vs_pre_action"]=select["random"]["random_switch"]
        if "random_switch" in q:del q["random_switch"]
        base=q[PRIMARY]
        merged={name:v.mean(1) for name,v in q.items()}
        if JOINT:
            grid=base.view(n,4,3,2)
            for j in range(4):merged["zone"+str(j)]=grid[:,j].mean((1,2))
            for j in range(3):merged["target"+str(j)]=grid[:,:,j].mean((1,2))
            for j in range(2):merged["budget"+str(j)]=grid[:,:,:,j].mean((1,2))
        codes=a.cpu().tolist() if a is not None else [()]*n
        commands=q["action"].long().cpu().tolist() if JOINT and a is not None else [()]*n
        data=torch.stack(list(merged.values()),1).cpu().tolist()
        for i,vals in enumerate(data):
            metrics.append(dict(case=i,seed=seed,split=split,arm=arm,order=".".join(map(str,codes[i])),
                                commands=".".join(map(str,commands[i])),**dict(zip(merged,vals))))
    return metrics


@torch.no_grad()
def run(seed,cal=False,dry=False):
    if cal:
        manifest=files(True);cfg={};panels={"cal":256}
    elif dry:
        cfg=calibration(RECORD);manifest=files(True)
        panels={"cal":256,"widebench":128}
    else:
        cfg=locked()
        manifest=read(RECORD/"lock.json")["weights"];panels=PANELS
    world,probe,plan=modules(seed,manifest)
    data=[];audit={};meta={};start=now()
    for split,n in panels.items():
        width=12 if split in ("place","both","widebench") else 8
        if dry and split=="widebench":
            import apparatus as sim
            m=sim.Rig(12)
            chunks=[sim.bank(m,*sim.specimens(m,split,i,32)) for i in range(0,n,32)]
            z={key:torch.cat([x[key] for x in chunks]) for key in chunks[0]}
        else:z=load(split,n)
        g=z["geo"]
        p,y,s=predict(world,g,width,z["read"])
        task=requests(g.device,not JOINT)
        one,pre,active=routes(plan,g,task,s)
        k=len(task)
        action=None
        if JOINT:
            idx=torch.arange(n,device=g.device)[:,None]
            planned=mission.choose(y)
            action=planned.gather(2,active[:,:,None]).flatten()
        # Separate online execution reconstructs the source and calls the two gauges in order.
        d=online(split,0,n,world,plan)
        audit[split]=verify(d,z,active,pre,p,action)
        val=measure(z,p,y)
        avg={a:t[:,:,7:].float().mean(2) for a,t in val.items()}
        if cal:
            meta=dict(pair=val[PRIMARY][:,:,7:].mean(0).tolist(),pre=float(by_path(val,pre)[PRIMARY].mean()),
                      random=float(avg[PRIMARY].mean()),active=float(by_path(val,active)[PRIMARY].mean()),
                      none=float(val[PRIMARY][:,:,0].mean()),changed=float((active!=pre).float().mean()))
            continue
        a=torch.full_like(active,cfg["fixed"])
        pairs=dict(active=active,none=torch.zeros_like(active),one=one,silent=active,wrong=active,pre=pre,fixed=a)
        if JOINT:
            basic=routes(probe,g,requests(g.device,True),s)[2]
            pairs.update(material=basic.expand(-1,k),per_goal=torch.tensor(cfg["per_goal"],device=g.device).expand(n,-1))
            avg["random_switch"]=(val["action"][:,:,7:]!=val["action"].gather(2,pre[:,:,None])).float().mean(2)
        select={name:by_path(val,ids) for name,ids in pairs.items() if name not in ("wrong","silent")}
        select["random"]=avg
        swapped,wrong,_=predict(world,g,width,z["read"].roll(1,0))
        select["wrong"]=against(z,swapped,wrong,active)
        select["silent"]=against(z,p[:,:1].expand_as(p),y[:,:1].expand_as(y),active)
        assert set(select)==set(ARMS)
        if seed==101 and split in ("test","both"):
            # Fixed example, independent of its outcome.
            case=0
            sample=dict(case=case,geo=g[case].tolist(),pair=active[case].tolist(),pre=pre[case].tolist(),
                reading=d["signal"][:k].tolist(),material=d["material"][:k].tolist(),estimate=d["estimate"][:k].tolist(),
                outcome={arm:{key:v[case].tolist() for key,v in q.items() if key!="random_switch"} for arm,q in select.items()})
            if JOINT:
                sample.update(forecast=y[case,active[case]].tolist(),reference=z["out"][case,active[case]].tolist())
            meta[split]=sample
        data.extend(output(seed,split,select,pairs,pre,active))
        print(split,seed,round(now()-start,2),audit[split]["maximum"],flush=True)
    if not cal:meta.update(save_rows(("dry" if dry else "confirm")+str(seed),data))
    return dict(**meta,audit=audit,work_units=sum(panels.values())*len(task),wall_s=now()-start)


def calibration(path):
    rows=list(details(path,LINE+"-cal2"))
    assert len(rows)==len(SEEDS)
    pair=np.mean([q["pair"] for q in rows],axis=0)
    fixed=int(pair.mean(0).argmin())
    per=pair.argmin(1)
    summary={name:float(np.mean([q[name] for q in rows])) for name in ("random","pre","active","none","changed")}
    summary["fixed"]=float(pair[:,fixed].mean())
    if JOINT:summary["per_goal"]=float(pair.min(1).mean())
    return dict(fixed=fixed+7,per_goal=(per+7).tolist(),control=min(CONTROLS,key=summary.get),
                calibration=summary,means=pair.tolist())


def freeze():
    for phase in ("prepare","pspeed","policy","cal2","dry"):list(details(RECORD,LINE+"-"+phase))
    manifest=files(True)
    receipt=read(RECORD/("receipt.json" if JOINT else "release.json"))
    assert receipt["weights"]==(inherited() if JOINT else manifest)
    assert len(manifest)==(8 if JOINT else 16)
    for key in ("apparatus.py","bank.py","plate.py","perception.py","training.py","policy.py"):
        from trial import W
        assert receipt["program"]["src/"+key]==digest(W/"src"/key)
    cfg=dict(rng=64231505 if JOINT else 63231505,bootstrap=50000,panels=PANELS,paths=PATHS,methods=ARMS,
             primary=PRIMARY,goals=mission.GOALS if JOINT else [],**calibration(RECORD))
    print(cfg["calibration"],cfg["control"])
    print("SEAL",lock(manifest,cfg))


if __name__=="__main__":freeze()
