"""Validate packaged corrective controls against precomputed digests and save non-test examples."""
import sys
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main(temp,file,work):
    root=temp/"physon-lab"
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None and all((temp/k).resolve().is_relative_to(root) for k in z.namelist())
        z.extractall(temp)
    sys.path.insert(0,str(root))
    import revised
    import suite
    toolkit=revised.RevisedSuite(101,"cuda",fast=True)
    sample=suite.load_npz(temp/"dev.npz")
    inputs={k:sample[k] for k in ("x","first","rate","ramp","A")}
    fields={}
    demos={}
    single=revised.RevisedSuite(101,"cuda")
    for method,expected in json.loads((temp/"hashes.json").read_text()).items():
        if method=="VDR":
            vals=toolkit.track(inputs,sample["rgb"],sample["depth"],"VD","LATCH")
            rgb,d=suite.load_camera(root/"sample","VD",root/"sample/camera.mkv")
            example=single.track(suite.load_npz(root/"sample/start.npz"),rgb,d,"VD","LATCH")
        else:
            seq=[dict(frame=t,**{k:sample[k][:,j] for k in ("xy","seen","known","broken")})
                 for j,t in enumerate((36,40,44,48))]
            vals=toolkit.observe(inputs,seq,method)
            a,p=single.stream.read_stream(root/"sample/observed.npz")
            example=single.observe(a,p,method)
        fields[method]={k:sha(vals[k])==h for k,h in expected.items()}
        assert all(fields[method].values()) and not example["violations"].any()
        include=("x","v","first","cause","work","work_labels","pending","suspicion","updates","confidence_history",
                 "tentative_history","first_history","released","tracked","seen","pre_x","pre_v","residual","violations")
        p=work/f"{method}.npz"
        with p.open("xb") as out:
            np.savez_compressed(out,**{k:example[k] for k in include if k in example})
        demos[method]=hashlib.sha256(p.read_bytes()).hexdigest()
        print("EQUAL",method,len(fields[method]),flush=True)
    (temp/"result.json").write_text(json.dumps(dict(checks=fields,examples=demos,peak=suite.torch.cuda.max_memory_allocated()/2**20)))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
