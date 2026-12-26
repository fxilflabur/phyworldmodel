"""Validate the standalone package against its input, and archive a non-test demonstration only."""
from pathlib import Path
import numpy as np
import os
import zipfile
import json
from build4 import W,S,sha,read,write_json

OUTPUTS=("demo19","demo32","record19","ft1_demo19")


def main():
    meta=read(W/"records/package.json")
    summaries={}
    tables={}
    example=S/"physon-ft"
    for name in OUTPUTS:
        file=W/(name+".npz")
        with np.load(file,allow_pickle=False) as z:
            y={k:z[k] for k in z.files}
        origin=int(y["origin"])
        assert np.array_equal(y["frames"],np.arange(origin,65))
        assert y["x"].shape==(1,65-origin,1600,2) and y["v"].shape==y["x"].shape
        assert np.isfinite(y["x"]).all() and np.isfinite(y["v"]).all()
        assert not y["violations"].any() and y["residuals"].max()<=32*np.finfo(np.float32).eps
        assert np.all((y["probability"]>=0)&(y["probability"]<=1))
        with np.load(example/f"example_{origin}.npz",allow_pickle=False) as raw:
            initial=raw["first"]>4*origin
            assert np.array_equal(y["x"][:,0],raw["x"][:,-1])
            assert np.array_equal(y["first"][~initial],raw["first"][~initial])
        shadow=name.startswith("record")
        assert y["record_only"].item()==shadow
        assert np.array_equal(y["live_end"],initial if shadow else y["first"]>256)
        summaries[name]=dict(sha=sha(file),stage=str(y["stage"]),origin=origin,seed=int(y["seed"]),
                             prediction=int(((y["first"]<=256)&initial).sum()),record_only=shadow,
                             removed=int((initial&~y["live_end"]).sum()),residual=y["residuals"].tolist(),
                             faults=y["violations"].tolist())
        tables[name]=y
    delta=np.linalg.norm(tables["demo19"]["x"][:,-1]-tables["record19"]["x"][:,-1],axis=-1).mean()
    assert float(delta)>0
    package=S/"physon-ft-examples.zip"
    with zipfile.ZipFile(package,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as f:
        for name in OUTPUTS:
            f.write(W/(name+".npz"),"examples/"+name+".npz")
    receipt=dict(program=sha(Path(__file__)),release=meta["package"]["sha"],cases=summaries,
                 mean_gap=float(delta),name=package.name,sha=sha(package),size=package.stat().st_size)
    write_json(W/"records/examples.json",receipt)
    print(receipt)


if __name__=="__main__":
    main()
