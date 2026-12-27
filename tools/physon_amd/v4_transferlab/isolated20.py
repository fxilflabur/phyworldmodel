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
        return api.sheet(initial,seq,step=="XB")
    p={k:d[k] for k in ("x","v","mass","materials","shell")}
    if step=="infer":
        photos=[(t,d["probe_rgb"][:,i],d["probe_depth"][:,i]) for i,t in enumerate(PULSE)]
        if part!="A":
            return api.infer(p,d["shape"],photos)
        stream=api.parent.assay(p)
        for args in photos:
            stream.frame(*args)
        return stream.finish()
    if part=="A":
        stream=api.track(p,prior)
        for i,t in enumerate(DATES):
            stream.frame(t,d[step+"_rgb"][:,i],d[step+"_depth"][:,i])
        return stream.finish()
    return api.fork(prior,step,protect=part=="V",keep_forces=True)


def examples(api,home,part,out):
    from transfer20 import ACTIONS,arrays,save
    docs={}
    def record(name,z):
        if "violations" in z:
            assert not z["violations"].any() and np.isfinite(z["x"]).all()
        f=out/(name+".npz")
        save(f,z)
        docs[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    if part=="P":
        p,seq=api.parent.parent.old.stream.read_stream(home/"earlier/base/prior/sample/observed.npz")
        for mode in ("X","XB"):
            for policy in ("LATCH","recheck","guarded"):
                record(mode+"_"+policy,api.sheet(p,seq,mode=="XB",policy))
    elif part=="A":
        dest=home/"sample20/motion"
        public=arrays(dest/"public.npz")
        for k in ("still","kick"):
            for mode in ("off","fixed","always","online"):
                record("motion_"+k+"_"+mode,api.motion(public,dest/"survey",dest/k,mode))
    else:
        tag="normal" if part=="B" else "long"
        dest=home/"sample20"/tag
        state=api.infer(arrays(dest/"public.npz"),(6 if part=="B" else 8,5,5),dest/"survey")
        record(tag+"_state",state)
        for branch in ACTIONS:
            for policy in ("direct","guarded"):
                y=api.fork(state,branch,policy=="guarded",True)
                assert y["parent_digest"]==state["digest"]
                record(tag+"_"+branch+"_"+policy,y)
    return docs


def run(root,path,part,out):
    assert sys.flags.isolated and not os.environ.get("PYTHONPATH")
    home=root/"physon-transfer"
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and all((root/p).resolve().is_relative_to(home) for p in z.namelist())
        z.extractall(root)
    sys.path.insert(0,str(home))
    from transfer20 import Transfer,arrays
    api=Transfer(101,"cuda",fast=part=="P")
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
    refs=examples(Transfer(101,"cuda"),home,part,out)
    (root/"proof.json").write_text(json.dumps(dict(fields=matches,examples=refs,n=64)),encoding="utf8")
    print("EXAMPLES",part,len(refs),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
