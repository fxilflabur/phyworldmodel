"""Isolated verification. This process can see only its extracted prediction kit and test inputs."""
from pathlib import Path
import sys
import os
import json
import hashlib
import zipfile
import numpy as np


def sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def predict(api,stage,name,d):
    if stage<=12:
        prefix={k:d[k] for k in ("x","first","rate","ramp","A")}
        if stage==11:
            series=[dict(frame=t,**{k:d[k][:,j] for k in ("seen","xy","known","broken")})
                    for j,t in enumerate((36,40,44,48))]
            return api.bonds(prefix,series,name)
        mode,method=name.split("_")
        return api.track2(prefix,d["rgb"],d["depth"],mode,method)
    state={k:v for k,v in d.items() if k not in ("rgb","depth","biased_v")}
    if stage==14 and name=="multi":
        state["v"]=d["biased_v"]
    w=api.stream(state,name,stage==14)
    if name!="open":
        for j,t in enumerate((8,20,32,44,56,68,80,96)):
            if name=="early" and t>32:
                break
            w.frame(t,d["rgb"][:,j],d["depth"][:,j])
    return w.finish()


def demos(api,stage,root,output):
    from suite14 import load_npz
    from suite import load_camera
    sample=root/"samples"
    prior=root/"prior/sample"
    items={}
    keys=("x","v","first","cause","work","work_labels","dynamic","update_frames","confidence","tracked",
          "seen","received","axis_a","axis_b","hit","impulse","energy","contact","overlap","correction",
          "jumps","mix","delta","online_x","probabilities","hypothesis","branch_x","branch_first","violations","residual")
    def save(name,y):
        assert np.isfinite(y["x"]).all() and not y["violations"].any()
        file=output/f"ft{stage}_{name}.npz"
        with file.open("xb") as f:
            np.savez_compressed(f,**{k:y[k] for k in keys if k in y})
        items[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    if stage==11:
        d,p=api.old.stream.read_stream(prior/"observed.npz")
        for arm in ("HR","LATCH","dense","selective"):
            save(arm,api.bonds(d,p,arm))
    elif stage==12:
        d=load_npz(prior/"start.npz")
        for mode in ("V","VD"):
            for name,folder,method in (("clear",prior,"old"),("jpeg",sample/"jpeg65","old"),("gate",sample/"jpeg65","gate")):
                rgb,z=load_camera(folder,mode)
                save(mode+"_"+name,api.track2(d,rgb,z,mode,method))
    elif stage==13:
        d=load_npz(sample/"ft13.npz")
        for mode in ("open","single","second","third","early","fixed","memoryless","rgb","multi","log"):
            save(mode,api.run3(d,sample/"ft13",mode))
    else:
        data=load_npz(sample/"ft14.npz")
        exact=load_npz(sample/"ft14_known.npz")
        for f in ("alt0","alt1","alt2","ft14"):
            save(f+"_joint",api.run3(data,sample/f,"multi",True))
            save(f+"_known",api.run3(exact,sample/f,"known",True))
    return items


def main(path,archive,stage,out):
    assert not os.environ.get("PYTHONPATH") and sys.flags.isolated
    root=path/"physon-fusion"
    with zipfile.ZipFile(archive) as f:
        assert not f.testzip() and all((path/k).resolve().is_relative_to(root) for k in f.namelist())
        f.extractall(path)
    sys.path.insert(0,str(root))
    import suite14
    d=suite14.load_npz(path/"inputs.npz")
    expected=json.loads((path/"expect.json").read_text())
    api=suite14.Fusion(101,"cuda",fast=stage<=12)
    results={}
    for key,target in expected.items():
        y=predict(api,stage,key,d)
        flags={k:sha(y[k])==h for k,h in target.items()}
        print("COMPARE",key,flags,flush=True)
        assert all(flags.values())
        results[key]=flags
        del y
    n=len(d["x"])
    del d,api
    demo=suite14.Fusion(101,"cuda")
    examples=demos(demo,stage,root,out)
    print("EXPORTED",stage,len(examples),flush=True)
    (path/"output.json").write_text(json.dumps(dict(fields=results,n=n,examples=examples)),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
