"""Unzip with no access to the parent search path. Compare hashes of full tensor values."""
from pathlib import Path
import os
import json
import hashlib
import sys
import numpy as np
import zipfile


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def deliver(api,d,part,step,prior):
    from transfer20 import DATES,PULSE
    if part=="P":
        initial={k:d[k] for k in ("x","first","A","rate","ramp")}
        seq=[dict(frame=t,**{k:d[k][:,i] for k in ("xy","known","seen","broken")})
                    for i,t in enumerate((36,40,44,48))]
        kind,method=step.split("_")
        return api.sheet(initial,seq,kind=="XB",method)
    p={k:d[k] for k in ("x","v","mass","materials","shell")}
    if step=="infer":
        photos=[(t,d["probe_rgb"][:,i],d["probe_depth"][:,i]) for i,t in enumerate(PULSE)]
        if part!="A":
            return api.infer(p,d["shape"],photos)
        stream=api.primary.parent.assay(p)
        for args in photos:
            stream.frame(*args)
        return stream.finish()
    if part=="A":
        stream=api.track(p,prior)
        for i,t in enumerate(DATES):
            stream.frame(t,d[step+"_rgb"][:,i],d[step+"_depth"][:,i])
        return stream.finish()
    return api.fork(prior,step)


def examples(api,home,part,out):
    from transfer20 import arrays,save
    docs={}
    def record(key,data):
        if "violations" in data:
            assert not data["violations"].any() and np.isfinite(data["x"]).all()
        f=out/(key+".npz")
        save(f,data)
        docs[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    if part=="P":
        p,seq=api.primary.parent.parent.old.stream.read_stream(home/"first/earlier/base/prior/sample/observed.npz")
        for key in ("X","XB"):
            for method in ("project","paired"):
                record(key+"_"+method,api.sheet(p,seq,key=="XB",method))
    elif part=="A":
        f=home/"example"
        p=arrays(f/"public.npz")
        for k in ("late","still"):
            record(k+"_online",api.primary.motion(p,f/"survey",f/k))
            record(k+"_terminal",api.motion(p,f/"survey",f/k))
    else:
        for which in ("normal","long"):
            src=home/"first/sample20"/which
            z=api.infer(arrays(src/"public.npz"),(8 if which=="long" else 6,5,5),src/"survey")
            record(which+"_state",z)
            for k in ("strike","side","twist","cycle","notch"):
                record(which+"_"+k,api.fork(z,k))
    return docs


def run(root,path,part,out):
    assert sys.flags.isolated and not os.environ.get("PYTHONPATH")
    home=root/"physon-followup"
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and all((root/p).resolve().is_relative_to(home) for p in z.namelist())
        z.extractall(root)
    sys.path.insert(0,str(home))
    from revision20 import FollowUp,arrays
    api=FollowUp(101,"cuda",fast=part=="P")
    inputs=arrays(root/"inputs.npz")
    expected=json.loads((root/"target.json").read_text())
    matches={}
    state=None
    for name,fields in expected.items():
        y=deliver(api,inputs,part,name,state)
        if name=="infer":
            state=y
        checks={k:digest(y[k])==v for k,v in fields.items()}
        print("MATCH",part,name,checks,flush=True)
        assert all(checks.values())
        matches[name]=checks
        del y
    del inputs,api
    refs=examples(FollowUp(101,"cuda"),home,part,out)
    (root/"proof.json").write_text(json.dumps(dict(fields=matches,examples=refs,n=64)),encoding="utf8")
    print("EXAMPLES",part,len(refs),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
