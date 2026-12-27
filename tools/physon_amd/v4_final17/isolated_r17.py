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
        w=model.assay(p,enhanced=stage==16)
        for j,t in enumerate(PULSES):
            w.frame(t,d["probe_rgb"][:,j],d["probe_depth"][:,j])
        return w.finish()
    if arm=="off":
        return model.roll(p,None,estimate=prediction)
    name,mode=arm.split("_")
    z=model.stream(p,mode,prediction)
    for j,t in enumerate(DATES):
        u=z.frame(t,d[name+"_rgb"][:,j],d[name+"_depth"][:,j])
        assert ("active" in u)==(t>=44)
    return z.finish()


def examples(model,home,stage,out):
    from field17 import load,output
    case=home/"trial"
    hashes={}
    def save(key,result):
        if "violations" in result:
            assert not result["violations"].any() and np.isfinite(result["x"]).all()
        file=out/(f"trial{stage}_"+key+".npz")
        output(file,result)
        hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    if stage==17:
        p,seq=model.parent.old.stream.read_stream(home/"base/prior/sample/observed.npz")
        for c in ("X","XB"):
            save(c,model.bonds(p,seq,"recheck",c=="XB"))
    else:
        p=load(case/"public.npz")
        est=model.infer(p,case/"survey",stage==16)
        save("estimate",est)
        save("off",model.roll(p,None,estimate=est))
        for kind in ("quiet","flex"):
            for mode in (("trust","local","always","rms") if stage==15 else ("trust",)):
                save(kind+"_"+mode,model.roll(p,case/kind,mode,est))
    return hashes


def main(root,file,stage,out):
    if not sys.flags.isolated or os.environ.get("PYTHONPATH"):
        raise RuntimeError("Isolate the portable environment")
    home=root/"physon-confirm"
    with zipfile.ZipFile(file) as z:
        assert not z.testzip() and all((root/k).resolve().is_relative_to(home) for k in z.namelist())
        z.extractall(root)
    sys.path.insert(0,str(home))
    import field17,confirm17
    model=confirm17.Confirmation(101,"cuda",fast=stage==17)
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
    samples=examples(confirm17.Confirmation(101,"cuda"),home,stage,out)
    (root/"proof.json").write_text(json.dumps(dict(fields=observed,examples=samples,n=64)),encoding="utf8")
    print("DEMOS",stage,len(samples),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
