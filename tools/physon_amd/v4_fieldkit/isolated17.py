"""The isolated process receives no research modules, ground-truth outcomes or material labels."""
from pathlib import Path
import os
import json
import hashlib
import numpy as np
import sys
import zipfile


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def predict(model,d,stage,arm,prediction):
    from field17 import DATES,PULSES
    if stage==17:
        initial={k:d[k] for k in ("x","first","A","rate","ramp")}
        seq=[dict(frame=t,**{name:d[name][:,j] for name in ("seen","xy","known","broken")})
                    for j,t in enumerate((36,40,44,48))]
        c,mode=arm.split("_")
        return model.bonds(initial,seq,mode,c=="XB")
    p={k:d[k] for k in ("x","v","mass","materials","shell","category","absent") if k in d}
    if arm=="estimate":
        w=model.assay(p)
        for j,t in enumerate(PULSES):
            w.frame(t,d["probe_rgb"][:,j],d["probe_depth"][:,j])
        return w.finish()
    z=model.stream(p,"local" if stage==16 else arm,prediction)
    if arm!="impact":
        for j,t in enumerate(DATES):
            z.frame(t,d["rgb"][:,j],d["depth"][:,j])
    return z.finish()


def examples(model,home,stage,out):
    from field17 import load,output
    case=home/"sample"
    hashes={}
    def save(key,result):
        if "violations" in result:
            assert not result["violations"].any() and np.isfinite(result["x"]).all()
        file=out/(f"ft{stage}_"+key+".npz")
        output(file,result)
        hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    if stage==15:
        p=load(case/"moving.npz")
        for arm in ("body","rigid","blocks","smooth","log","point","visible","memoryless","local"):
            save(arm,model.roll(p,case/"tracking",arm))
    elif stage==16:
        p=load(case/"public.npz")
        estimates={k:model.infer(p,case/("survey"+k)) for k in ("A","B")}
        prior=dict(estimates["A"])
        for k,v in (("material","mean"),("sd","sd"),("prob","missing")):
            prior[k]=np.array([model.meta["prior"][v]],np.float32)
        prior["absent"]=prior["prob"]>=model.code["16"][1]
        save("prior_estimate",prior)
        save("prior",model.roll(p,None,estimate=prior))
        for tag in ("A","B"):
            est=estimates[tag]
            save(tag+"_estimate",est)
            save(tag+"_impact",model.roll(p,None,estimate=est))
            save(tag+"_joint",model.roll(p,case/("impact"+tag),estimate=est))
    else:
        p,seq=model.parent.old.stream.read_stream(home/"base/prior/sample/observed.npz")
        for flag in ("X","XB"):
            for arm in ("HR","LATCH","force","dense","kv","self","bias","blind"):
                result=model.bonds(p,seq,arm,flag=="XB")
                save(flag+"_"+arm,result)
    return hashes


def main(root,file,stage,out):
    if not sys.flags.isolated or os.environ.get("PYTHONPATH"):
        raise RuntimeError("Isolate the portable environment")
    home=root/"physon-field"
    with zipfile.ZipFile(file) as z:
        assert not z.testzip() and all((root/k).resolve().is_relative_to(home) for k in z.namelist())
        z.extractall(root)
    sys.path.insert(0,str(home))
    import field17
    model=field17.FieldLab(101,"cuda",fast=stage==17)
    d=field17.load(root/"inputs.npz")
    expected=json.loads((root/"target.json").read_text())
    observed={}
    estimate=None
    for key,t in expected.items():
        y=predict(model,d,stage,key,estimate)
        if key=="estimate":
            estimate=y
        eq={name:signature(y[name])==h for name,h in t.items()}
        print("ISOLATED",stage,key,eq,flush=True)
        assert all(eq.values())
        observed[key]=eq
        del y
    del d,model
    samples=examples(field17.FieldLab(101,"cuda"),home,stage,out)
    (root/"proof.json").write_text(json.dumps(dict(fields=observed,examples=samples,n=64)),encoding="utf8")
    print("DEMOS",stage,len(samples),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
