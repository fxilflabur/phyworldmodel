"""Checked, isolated execution from the extracted public runtime ZIP."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import sys
import zipfile
import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def cases64(work):
    stage=work.parent/"physon-v04-fast-20261226"
    meta=read(stage/"records/samples/independent_0.json")["result"]["files"]
    shards=[]
    for i in (0,16,32,48):
        p=stage/f"prefixes/p_{i}.pt"
        assert sha(p)==meta[p.name]
        shards.append(torch.load(p,weights_only=True,map_location="cpu"))
    payload={k:torch.cat([v[k] for v in shards]).numpy() for k in ("A","rate","ramp","first","x","damage")}
    for at in (19,32):
        yield dict(payload,x=payload["x"][:,:at+1],damage=payload["damage"][:,:at+1],
                   first=np.where(payload["first"]>4*at,257,payload["first"]))


def report(root,work):
    sys.path.insert(0,str(root))
    from predict_cuda import CudaPredictor
    from predict_ft import Predictor,read_case
    ref=Predictor(root,"ft2",101,"cuda")
    data=[read_case(root/f"example_{at}.npz") for at in (19,32)]
    data+=list(cases64(work))
    rows=[]
    for b in (1,64):
        model=CudaPredictor(root,101,b)
        for case in data:
            if len(case["x"])!=b:
                continue
            result=ref.predict(case)
            test=model.predict(case)
            assert set(test)==set(result)
            checks={k:bool(test[k].dtype==v.dtype and np.array_equal(test[k],v)) for k,v in result.items()}
            assert all(checks.values()),checks
            assert not test["violations"].any()
            rows.append(dict(batch=b,origin=int(test["origin"]),equal=checks,finite=bool(np.isfinite(test["x"]).all()),
                             events=int(((case["first"]==257)&(test["first"]<=256)).sum())))
    assert len(rows)==4
    return rows


def main(work,archive):
    assert not os.environ.get("PYTHONPATH")
    index=read(work/"records/package-cuda.json")
    src=archive/index["name"]
    assert sha(src)==index["sha"]
    with TemporaryDirectory(dir=work/"state",prefix="cuda_unpack_") as temp:
        with zipfile.ZipFile(src) as z:
            assert set(z.namelist())=={"physon-ft-cuda/"+key for key in [*index["files"],"manifest.json"]}
            z.extractall(temp)
        root=Path(temp)/"physon-ft-cuda"
        assert sha(root/"manifest.json")==index["manifest"]
        results=report(root,work)
    print(json.dumps(dict(package=index["sha"],qa=sha(Path(__file__)),checks=results,stage="cuda-qa",
                          work_units=260,peak_mib=torch.cuda.max_memory_allocated()/2**20,clean=True)))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
