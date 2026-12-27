"""Compare the shipped code with reference hashes, then export independent illustration runs."""
from pathlib import Path
import sys
import os
import hashlib
import zipfile
import numpy as np
import json


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def predict(s,stage,method,d):
    if stage==10:
        return s.impact(d,method)
    prefix={k:d[k] for k in ("x","first","rate","ramp","A")}
    if stage==8:
        readings=[dict(frame=t,**{k:d[k][:,j] for k in ("xy","seen","known","broken")})
                  for j,t in enumerate((36,40,44,48))]
        return s.observe(prefix,readings,method)
    mode="VD" if method=="VD8" else method
    return s.track(prefix,d["rgb"],d["depth"],mode,"ENERGY" if method=="VD8" else "HR")


def examples(kit,s,stage,out):
    from suite import load_npz,load_camera
    path=out/f"ft{stage}"
    path.mkdir(parents=True,exist_ok=False)
    folder=kit/"sample"
    if stage==10:
        inputs=load_npz(folder/"volume.npz")
        names=("multi","homogeneous","ghost","uncut")
    elif stage==8:
        inputs=load_npz(folder/"observed.npz")
        names=("HR","HOLD","REVISE","ENERGY","OPEN")
    else:
        inputs=load_npz(folder/"start.npz")
        rgb,z=load_camera(folder,"VD",folder/"camera.mkv")
        original,d=load_camera(folder,"VD")
        assert np.array_equal(rgb,original) and np.array_equal(z,d)
        inputs.update(rgb=rgb,depth=z)
        names=("S","V","D","VD","A","VD8")
    files={}
    for name in names:
        y=predict(s,stage,name,inputs)
        assert not y["violations"].any() and np.isfinite(y["x"]).all()
        if stage==9 and name=="VD":
            other=predict(s,stage,name,dict(inputs,rgb=original,depth=d))
            assert all(np.array_equal(y[key],other[key]) for key in y)
        if stage==10:
            include=list(y)
        else:
            include=["x","v","frames","first","cause","live","violations","residual","work","work_labels",
                     "pending","suspicion","confidence_history","tentative_history","first_history","released",
                     "updates","seen","tracked","pre_x","pre_v"]
        f=path/(name+".npz")
        with f.open("xb") as stream:
            np.savez_compressed(stream,**{k:y[k] for k in include if k in y})
        files[name]=hashlib.sha256(f.read_bytes()).hexdigest()
        print("DEMO",stage,name,flush=True)
    return files


def main(temp,file,stage,demo):
    assert not os.environ.get("PYTHONPATH")
    kit=temp/"physon-parallel"
    with zipfile.ZipFile(file) as f:
        assert f.testzip() is None
        assert all((temp/n).resolve().is_relative_to(kit) for n in f.namelist())
        f.extractall(temp)
    sys.path.insert(0,str(kit))
    import suite
    s=suite.Suite(101,"cuda",fast=stage!=10)
    source=suite.load_npz(temp/"development.npz")
    checks={}
    for key,target in json.loads((temp/"expected.json").read_text()).items():
        y=predict(s,stage,key,source)
        records={k:signature(y[k])==digest for k,digest in target.items()}
        print("VERIFY",stage,key,records,flush=True)
        assert all(records.values())
        checks[key]=records
        del y
    del s,source
    single=suite.Suite(101,"cuda")
    files=examples(kit,single,stage,demo)
    data=dict(fields=checks,illustrations=files,isolated=True,video_checked=stage==9,n=64,seed=101,
              peak=suite.torch.cuda.max_memory_allocated()/2**20)
    (temp/"checked.json").write_text(json.dumps(data),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
