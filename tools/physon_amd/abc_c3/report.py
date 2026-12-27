"""Post-acceptance decomposition of impacts using only the locked per-source output.
No alternative selection, model updates or affected acceptance switches.
"""
from pathlib import Path
import json,argparse
import numpy as np
from analysis_shared import grid,records,crossed,load

LINE="c"
ROOT=Path(__file__).resolve().parents[3]
FOLDER="abc_"+("ac" if LINE=="j" else LINE)+"3"
R=ROOT/"results"/FOLDER/"records"
FILE=ROOT/"results"/(FOLDER+"_delivery")/"effects.json"


def diagnostic():
    cfg=load(R/"lock.json")["settings"]
    cells=list(records(R,LINE+"-confirm"))
    main={"a":"rank","b":"split","j":"active","c":"active"}[LINE]
    base="ft2" if LINE in ("a","b") else "none"
    panels={"test":256,"place":128} if LINE=="b" else cfg["panels"]
    rep=2 if LINE in ("a","b") else 1
    book={}
    for split,n in panels.items():
        by={name:[v for v in cells if v["split"]==split and v["arm"]==name] for name in set(r["arm"] for r in cells)}
        def val(method,key):
            return grid(by[method],key,n,rep)
        def delta(key,ctrl=base,method=main):
            return val(method,key)-val(ctrl,key)
        def report(x,y=None):
            a=crossed(x,seed=cfg["rng"]+941) if split in ("test","both") else dict(delta=float(x.mean()))
            if y is not None and y.mean()>0.:a["relative"]=float(x.mean()/y.mean())
            return a
        vals={}
        if LINE=="b":
            v=delta("vel").mean(1)
            k=delta("ke").mean(1)
            vals.update(both=int(((v<0)&(k<0)).sum()),tradeoff=int(((v<0)&(k>0)).sum()),
                        neither=int(((v>=0)&(k>=0)).sum()),sources=n)
            for key in ("ke","signed_ke","internal_impulse","force"):
                vals[key]=report(delta(key),val(base,key))
            vals["b2_energy"]=report(delta("ke","b2"),val("b2","ke"))
        elif LINE=="a":
            expense=delta("total")-delta("track")
            assert np.allclose(delta("total"),delta("regret"),atol=8.e-7)
            vals["damage_term"]=report(expense)
            for key in ("track","collateral","total","achieved","hit","care","same"):
                vals[key]=report(delta(key),val(base,key))
        else:
            for key in ("k","critical","reaction"):
                vals[key]=report(delta(key),val(base,key))
            if LINE=="j":
                # Same path means the environment and exploration cost are identical.
                charge=val(main,"probe")
                physical=delta("terminal","none","silent")
                action=delta("total","silent")
                assert np.allclose(charge+physical+action,delta("total"),atol=2.e-6)
                assert np.allclose(physical,val("silent","physical_effect"),atol=1.e-6)
                vals["measurement"]=report(charge)
                vals["physical"]=report(physical)
                vals["reading"]=report(action)
                vals["net_no_cost"]=report(physical+action)
                vals["material_policy"]=report(delta("total","material"),val("material","total"))
                vals["bad_feedback"]=report(delta("total","wrong"))
                vals["success"]=report(delta("success"))
                changed=val(main,"switch")
                decisions=val(main,"vs_pre_action")
                assert (decisions<=changed+1.e-6).all()
                vals["conversion"]=float(decisions.sum()/changed.sum()) if changed.sum() else None
                vals["adapt_action"]=report(decisions)
                vals["extra_action"]=report(val(main,"changed_action"))
                vals["active_vs_one"]=report(delta("total","one"))
            else:
                vals["same_state_reading"]=report(delta("error","silent"),val("silent","error"))
                vals["wrong"]=report(delta("error","wrong"))
                vals["active_vs_one"]=report(delta("error","one"))
        book[split]=vals
    return dict(role="posthoc_descriptive_only",panels=book)


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    a=arg.parse_args()
    q=diagnostic()
    if not a.check:
        with FILE.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(q,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n")
    def match(x,y):
        if type(x)==dict:
            assert x.keys()==y.keys()
            for k,v in x.items():match(v,y[k])
        elif type(x)==float:assert abs(x-y)<1.e-10
        else:assert x==y
    match(load(FILE),q)
    print("EFFECTS",LINE,"OK")


if __name__=="__main__":main()
