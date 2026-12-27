"""B5 formal decisions. Never give reference interventions to the online event classifier."""
import numpy as np
from analysis_shared import load,details,records,grid,events,crossed

PANELS=dict(test=256,place=128,low=64)


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    data=list(records(path,"b-confirm"))
    assert len(data)==sum(PANELS.values())*8*2*len(cfg["models"])
    assert len(data)==len({(r["case"],r["seed"],r["origin"],r["split"],r["arm"]) for r in data})
    check={key:max(float(r[key]) for r in data) for key in ("work_gap","potential_gap")}
    assert max(check.values())<2.e-6
    assert sum(v["causal"] for v in details(path,"b-confirm"))==8
    panels={}
    for panel,n in PANELS.items():
        p=[r for r in data if r["split"]==panel]
        summary={}
        for origin in ("all","19","32"):
            table={};effects={};cases={}
            count=2 if origin=="all" else 1
            for tag in cfg["models"]:
                group=[r for r in p if r["arm"]==tag and (count==2 or r["origin"]==origin)]
                cases[tag]={k:grid(group,k,n,count) for k in ("vel","ke","fp","fn","ghost","lost","support","internal_impulse","pos","commits")}
                d={k:float(t.mean()) for k,t in cases[tag].items() if k not in ("fn","fp")}
                d.update(events(group))
                d["end_ghost"]=float(np.mean([float(q["end_ghost"]) for q in group]))
                d["loss_rate"]=d["lost"]/d["support"]
                d["timing"]=None if d["tp"]==0 else sum(float(q["time_abs"]) for q in group)/d["tp"]
                valid=[q for q in group if float(q["near16_angles"])>0]
                d["near_cos"]=float(np.mean([float(q["near16_cos"]) for q in valid])) if valid else None
                d["near_imp"]=float(np.mean([float(q["near16_imp"]) for q in valid])) if valid else None
                assert cases[tag]["commits"].max()<=cfg["cap"]*32
                table[tag]=d
            base=cases["b3"]
            for tag,z in cases.items():
                if tag=="b3":continue
                result={}
                for k in ("vel","fn","fp","ghost","ke","internal_impulse","pos"):
                    v=z[k]-base[k]
                    r=crossed(v,2,seed=cfg["rng"]) if count==2 and panel!="low" and k in ("vel","fn","ghost") else {"delta":float(v.mean())}
                    r["relative"]=float(v.mean()/base[k].mean()) if base[k].mean()!=0 else None
                    result[k]=r
                result["support_delta"]=table[tag]["loss_rate"]-table["b3"]["loss_rate"]
                result["f1_delta"]=None if table[tag]["f1"] is None or table["b3"]["f1"] is None else table[tag]["f1"]-table["b3"]["f1"]
                effects[tag]=result
            summary[origin]=dict(table=table,effects=effects)
        panels[panel]=summary
    main=panels["test"]["all"]["effects"]["guard"]
    checks={}
    for metric in ("fn","ghost"):
        r=main[metric]
        checks[metric]=r["relative"]<=-.03 and r["corrected_hi"]<0 and r["lower_seeds"]>=6
    checks.update(speed=main["vel"]["relative"]<=0.,impulse=main["internal_impulse"]["relative"]<=0.,
         energy=main["ke"]["relative"]<=.02,support=main["support_delta"]<=.005,
         spurious=main["fp"]["relative"]<=.10,event=main["f1_delta"]>=0.,
         low=panels["low"]["all"]["table"]["guard"]["fp"]==0)
    return dict(accepted=all(checks.values()),checks=checks,panels=panels,numerics=check,selected="guard")
