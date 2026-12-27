"""Additional descriptive contrasts from already frozen decisions. No changes to the main gate."""
from pathlib import Path
import json,argparse
import numpy as np
from analysis_shared import grid,records,crossed,load

SOURCE=Path(__file__).resolve().parents[3]/"results"/"abc_c4"
IN=SOURCE/"records"
OUT=SOURCE.with_name(SOURCE.name+"_delivery")/"effects.json"


def extra():
    cfg=load(IN/"lock.json")["settings"]
    stage=load(IN/"lock.json")["stage"]
    rows=list(records(IN,stage+"-confirm"))
    result={}
    for split,n in cfg["panels"].items():
        subset=[r for r in rows if r["split"]==split]
        groups={a:[r for r in subset if r["arm"]==a] for a in set(r["arm"] for r in subset)}
        def x(name,key):
            return grid(groups[name],key,n,2 if stage in ("a","b") else 1)
        def contrast(d,base=None):
            q=crossed(d,seed=cfg["rng"]+173) if split in ("test","both") else dict(delta=float(d.mean()))
            if base is not None and base.mean()>0.:q["relative"]=float(d.mean()/base.mean())
            return q
        info={}
        for name in ("c3","point","kernel"):
            for metric in ("error","reaction_all","rps_all","threshold_hit","threshold_band","breaks"):
                ref=x(name,metric)
                info[name+"_"+metric]=contrast(x("posterior",metric)-ref,ref)
        for k in ("error","reaction","k","threshold"):
            none=x("posterior",k+"_none")
            info["observed_"+k]=contrast(x("posterior",k)-none,none)
        info["residual"]=contrast(x("posterior","reaction")-x("posterior","uncorrected"),x("posterior","uncorrected"))
        info["shifted"]=contrast(x("posterior","shifted")-x("point","shifted"),x("point","shifted"))
        result[split]=info
    return dict(posthoc=True,panels=result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    a=parser.parse_args()
    val=extra()
    if not a.check:
        with OUT.open("x",encoding="utf8",newline="\n") as f:f.write(json.dumps(val,sort_keys=True,allow_nan=False,indent=2)+"\n")
    def eq(t,u):
        if isinstance(t,dict):
            assert t.keys()==u.keys()
            for k,v in t.items():eq(v,u[k])
        elif isinstance(t,float):assert abs(t-u)<1.e-9
        else:assert t==u
    eq(load(OUT),val)
    print("Verified post-hoc effects for",SOURCE.name)


if __name__=="__main__":main()
