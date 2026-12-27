"""Additional descriptive contrasts from already frozen decisions. No changes to the main gate."""
from pathlib import Path
import json,argparse
import numpy as np
from analysis_shared import grid,records,crossed,load

SOURCE=Path(__file__).resolve().parents[3]/"results"/"abc_b4"
IN=SOURCE/"records"
OUT=SOURCE.with_name(SOURCE.name+"_delivery")/"effects.json"


def extra():
    cfg=load(IN/"lock.json")["settings"]
    stage=load(IN/"lock.json")["stage"]
    rows=list(records(IN,stage+"-confirm"))
    result={}
    for split,n in [("test",256),("place",128),("low",64)]:
        subset=[r for r in rows if r["split"]==split]
        groups={a:[r for r in subset if r["arm"]==a] for a in set(r["arm"] for r in subset)}
        def x(name,key):
            return grid(groups[name],key,n,2 if stage in ("a","b") else 1)
        def contrast(d,base=None):
            q=crossed(d,seed=cfg["rng"]+173) if split in ("test","both") else dict(delta=float(d.mean()))
            if base is not None and base.mean()>0.:q["relative"]=float(d.mean()/base.mean())
            return q
        info={}
        for key in ("vel","ke","near16_cos","internal_impulse"):
            origin=x("d00",key);truth=x("d15",key)
            if key=="near16_cos":
                valid=x("d00","near16_valid")
                if not valid.any():continue
                info["near16_valid"]=float(valid.mean())
            for tag,name in (("timing","d01"),("missed","d02"),("spurious","d04"),("events","d07"),("K","d08")):
                diff=x(name,key)-origin
                if key=="near16_cos":
                    info[tag+"_cos"]=float(diff.sum()/valid.sum())
                else:info[tag+"_"+key]=contrast(diff,origin)
            if key=="vel":
                interaction=x("d08",key)-truth-origin+x("d07",key)
                info["interaction"]=contrast(interaction)
                info["K_after_events"]=contrast(truth-x("d07",key),x("d07",key))
                info["K_harms"]=int((x("d08",key).mean(1)>origin.mean(1)).sum())
                info["K_helps_after_events"]=int((truth.mean(1)<x("d07",key).mean(1)).sum())
                info["casewise"]=[[round(float(v),8) for v in row] for row in np.stack([x(a,key).mean(1)
                                for a in ("d00","d08","d07","d15","d02","d04")],1)]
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
