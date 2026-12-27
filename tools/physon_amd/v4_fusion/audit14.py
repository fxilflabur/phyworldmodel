"""All tuning and causal interventions are restricted to calibration and development data."""
import sys
import torch
import numpy as np
from statistics import mean
from gate32 import W,R,S,digest,read,persist,success
from base14 import SEEDS,build,prior2,prior_view,solid,packets,strict,advance,POLICY,elapsed,timed,parents
from memory11 import propagate,CANDIDATES
from cache14 import captured,jpeg,receipt,BLOCKS
from restore12 import rollout12
from scenes13 import Mesh3,generate3
from rig13 import Rig,take_images
from volume13 import DATES,STEPS,expand
from observer13 import predict
from belief14 import bank
from fit14 import learned,paths,filename,EPOCHS
from metrics14 import score11,score12,score13,cost

CAL_SEEDS=(101,102)
LEVELS=(.002,.003,.0045,.0065,.010,.018,.040)
VEL=(.70,.85,1.,1.15)
FIXED=((.60,.25),(.72,.43),(.84,.43),(.92,.65),(.95,.84))
TEMP=(.25,.50,.75,1.,1.5,2.,3.,5.)
GRID={11:9,12:7,13:9,14:1}


class Gain:
    def __init__(self,net,beta):
        self.net,self.beta=net,beta

    def __call__(self,x):
        z,w=self.net(x)
        return torch.cat((z[...,:3],z[...,3:]*self.beta),-1),w


def select11(info):
    ref=info[-1]
    out=[]
    for j,arms in enumerate(info[:-1]):
        errors=[]
        penalty=0
        for k,v in arms.items():
            r=ref[k]
            penalty+=sum((v["drag255"]>.95*r["drag255"],v["pos"]>1.02*r["pos"],
                          v["kin_abs"]>1.05*r["kin_abs"],v["lost255"]>1.05*r["lost255"],
                          v["f1"]<r["f1"]-.01))
            errors.append(.40*v["drag255"]/r["drag255"]+.25*v["pos"]/r["pos"]+
                     .15*v["kin_abs"]/r["kin_abs"]+.10*v["lost255"]/r["lost255"]+.10*(1.-v["f1"]))
        out.append((int(penalty),mean(errors),j))
    return min(out)[-1],out


def pick_settings(records):
    rows=records[11]
    j,loss=select11(rows)
    out={"memory":CANDIDATES[j]}
    evidence={"memory":loss}
    for mode in ("V","VD"):
        vals=[]
        for row in records[12]:
            def err(case):
                v=row[mode+case]
                return v["pos"]+.25*v["vel"]+.000002*v["early_survivor"]
            vals.append(.75*err("jpeg")+.25*err("clear"))
        out[mode]=LEVELS[int(np.argmin(vals))]
        evidence[mode]=vals
    m=[r["motion"] for r in records[13]]
    val=[k["pos"]+.12*k["vel"]+.015*(1.-k["f1"]) for k in m]
    out["velocity"]=VEL[int(np.argmin(val[:4]))]
    out["fixed"]=FIXED[int(np.argmin(val[4:]))]
    evidence["motion"]=val
    for key in ("learned","explicit"):
        loss=records[14][0][key]
        out[key]=TEMP[int(np.argmin(loss))]
        evidence[key]=loss
    return out,evidence


def tune11(index):
    d=prior2("cal")
    view=prior_view(d)
    stats=[]
    for seed in CAL_SEEDS:
        m,base,methods=build(seed)
        net=learned(11,seed)
        arms={}
        for mode in ("X","XB"):
            seq=packets(m,d,mode=="XB")
            if index==8:
                y=advance(m,base,methods["HR"],view,seq,POLICY,True)
            else:
                y=propagate(m,base,methods["HR"],view,seq,net,CANDIDATES[index])
            arms[mode]=cost(*score11(y,d))
            del y
        stats.append(arms)
    return stats,4*64


def tune12(index):
    d=prior2("cal")
    view=prior_view(d)
    frames,mask=captured(d["x"],2026131201)
    lowered,_,_=jpeg(frames,65)
    stats=[]
    for seed in CAL_SEEDS:
        m,base,methods=build(seed)
        arms={}
        for mode in ("V","VD"):
            net=learned(12,seed,mode)
            for name,clip in (("clear",frames),("jpeg",lowered)):
                y=rollout12(m,base,methods["HR"],view,clip,net,mode,"gate",LEVELS[index])
                arms[mode+name]=cost(*score12(y,d,mask,mode))
                del y
        stats.append(arms)
    return stats,8*64


def tune13(index):
    m=Mesh3("cuda")
    rig=Rig(m)
    z=generate3(m,13,"cal",0,64)
    frames=take_images(rig,z["truth"],13,"cal",0)
    stats=[]
    for seed in CAL_SEEDS:
        net=solid(seed)
        if index<4:
            observer=Gain(learned(13,seed),VEL[index])
            y=predict(rig,net,observer,z["public"],frames)
        else:
            a,b=FIXED[index-4]
            y=predict(rig,net,None,z["public"],frames,"fixed",alpha=a,beta=b)
        stats.append(dict(motion=cost(*score13(y,z["truth"]))))
        del y
    return stats,128


def tune14(index):
    m=Mesh3("cuda")
    rig=Rig(m)
    stats=[]
    for seed in CAL_SEEDS:
        net=solid(seed)
        posterior=learned(14,seed)
        scores={"learned":[],"explicit":[]}
        for j in range(2):
            z=generate3(m,14,"cal",j*16,16)
            frames=take_images(rig,z["truth"],14,"cal",j)
            y,q=bank(rig,net,z["public"],frames,posterior,1.)
            for key in scores:
                scores[key].append(q[key][:,-1])
        label=torch.arange(4,device=m.device).repeat(32)
        stats.append({key:[float(torch.nn.functional.cross_entropy(torch.cat(a)/temp,label)) for temp in TEMP]
                              for key,a in scores.items()})
    return stats,256


@torch.no_grad()
def tune(stage,index):
    assert not (R/"lock.json").exists() and 0<=index<GRID[stage]
    strict()
    results,n={11:tune11,12:tune12,13:tune13,14:tune14}[stage](index)
    if stage!=14:
        avg={k:{z:mean(row[k][z] for row in results) for z in v} for k,v in results[0].items()}
    else:
        avg={k:np.mean([r[k] for r in results],0).tolist() for k in results[0]}
    return dict(source="cal",stage=stage,index=index,seeds=CAL_SEEDS,measurements=results,avg=avg,work_units=n)


def select():
    assert not (R/"lock.json").exists()
    parents(True)
    success("tune",sum(GRID.values()))
    success("fit",32)
    records={}
    weights={}
    caches={}
    for stage,n in GRID.items():
        rows=[]
        for j in range(n):
            q=read(R/f"tune/tune{stage}_{j}.json")["result"]
            assert q["source"]=="cal" and q["seeds"]==list(CAL_SEEDS)
            rows.append(q["avg"])
        records[stage]=rows
        for j in range(BLOCKS[stage]+1):
            z=receipt(stage,j)
            assert z["group"] in ("fit","dev") and digest(S/"work"/z["name"])==z["sha"]
            caches[z["name"]]=z["sha"]
        for seed in SEEDS:
            x=read(R/f"fit/fit{stage}_{seed}.json")["result"]
            for arm in paths(stage):
                z=x["models"][arm]
                f=S/"models"/filename(stage,seed,arm)
                assert z["name"]==f.name and digest(f)==z["sha"]
                values=[row[1] for row in z["loss"]]
                assert z["best"]==min(values)==values[z["choice"]-1] and len(values)==EPOCHS[stage]
                weights[f.name]=z["sha"]
    settings,costs=pick_settings(records)
    assert len(set(weights.values()))==40 and len(caches)==44
    persist("strategy",dict(settings=settings,costs=costs,weights=weights,cache=caches,seeds=SEEDS,
            source="fit+dev+cal",program=digest(W/"src/audit14.py")))
    print("CALIBRATED",settings,costs,flush=True)


def guard(stage,seed):
    from guard14 import check
    return check(stage,seed)


if __name__=="__main__":
    select()
