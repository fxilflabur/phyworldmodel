"""Create an interactive fixture's source data outside the predictor. Only one synthetic case."""
import sys
from pathlib import Path
import zipfile
import hashlib
import json
import os
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(work,archive):
    assert not os.getenv("PYTHONPATH")
    root=archive/"physon-observer"
    sys.path.insert(0,str(root))
    from stream7 import Predictor,read_stream,verify
    m=verify()
    source=json.loads((work/"records/package.json").read_text(encoding="utf8"))
    assert sha(root/"manifest.json")==source["manifest"] and m==source["meta"]
    prefix,series=read_stream(root/"sample.npz")
    dest=work/"demo"
    dest.mkdir()
    jobs=[("OPEN","OPEN",[])]
    for tag in ("X","XB"):
        packets=series if tag=="XB" else [{k:v for k,v in row.items() if k not in ("known","broken")} for row in series]
        for k in ("K","N","M","R","IR","H","HR","LAST-HR"):
            jobs.append((tag+"_"+k,k,packets))
    example={}
    for name,mode,seq in jobs:
        model=Predictor(mode=mode,device="cuda")
        y=model.predict(prefix,seq)
        assert not y["violations"].any() and y["x"].shape==(1,33,1600,2)
        assert np.all(y["first"][prefix["first"]<=128]==prefix["first"][prefix["first"]<=128])
        assert np.array_equal(y["first"]<=256,~y["live"])
        assert np.array_equal(y["cause"]>0,(y["first"]<=256)&(prefix["first"]==257))
        if not name.startswith("XB"):
            assert not (y["cause"]==2).any()
        if mode in ("OPEN","N","K"):
            assert not (y["cause"]==3).any()
        out=dest/(name+".npz")
        keep=("x","v","frames","first","live","cause","posterior","count","violations","residual",
              "parent","seed","mode","updates","pre_x","pre_v","materials","observations")
        np.savez_compressed(out,**{k:y[k] for k in keep if k in y})
        example[name]=dict(mode=mode,hash=sha(out),predicted=int((y["cause"]==1).sum()),
                           reported=int((y["cause"]==2).sum()),inferred=int((y["cause"]==3).sum()),
                           frames=y["updates"].tolist(),peak_residual=float(y["residual"].max()))
        del model,y
    # Predictions were closed before opening this non-test reference.
    truth=work/"fixture-truth.npz"
    assert sha(truth)==m["demo"]["demo_reference"]
    with np.load(truth,allow_pickle=False) as f:
        target=f["x"]
        for name,row in example.items():
            with np.load(dest/(name+".npz"),allow_pickle=False) as a:
                row["end"]=float(np.linalg.norm(target[:,-1]-a["x"][:,-1],axis=-1).mean())
                assert np.array_equal(a["x"][:,0],target[:,0])
    file=archive/"physon-ft7-example.zip"
    with zipfile.ZipFile(file,"x",compression=zipfile.ZIP_STORED) as z:
        z.write(truth,"demo/reference.npz")
        for name in example:
            z.write(dest/(name+".npz"),"demo/"+name+".npz")
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None and len(z.namelist())==18
    rec=dict(name=file.name,sha=sha(file),size=file.stat().st_size,cases=example,source=source["sha"],
             script=sha(Path(__file__)),synthetic_id=m["demo"]["sample"],reference=sha(truth))
    with (work/"records/examples.json").open("x",encoding="utf8") as f:
        json.dump(rec,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("DEMO",file.name,rec["size"],rec["sha"],flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
