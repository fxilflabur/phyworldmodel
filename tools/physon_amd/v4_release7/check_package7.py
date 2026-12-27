"""No project modules in the worker. Load only the extracted release and the masked dev stream."""
from pathlib import Path
import sys
import os
import json
import hashlib
import zipfile
import numpy as np


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main(root,package,label):
    assert not os.getenv("PYTHONPATH")
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
        assert all((root/k).resolve().is_relative_to(root/"physon-observer") for k in z.namelist())
        z.extractall(root)
    sys.path.insert(0,str(root/"physon-observer"))
    from stream7 import Predictor,read_stream,torch
    prefix,samples=read_stream(root/"dev.npz")
    reference=json.loads((root/"expected.json").read_text())
    rows=[]
    for mode,target in reference.items():
        model=Predictor(mode=mode,device="cuda",fast=True)
        output=model.predict(prefix,samples)
        fields={k:sha(output[k])==v for k,v in target.items()}
        if not all(fields.values()):
            print("Field discrepancy",mode,fields,flush=True)
            raise ValueError("isolated inference differs from the locked evaluation")
        rows.append(dict(mode=mode,fields=fields,equal=all(fields.values()),finite=bool(np.isfinite(output["x"]).all())))
        print("ISOLATED",mode,len(fields),flush=True)
        del model,output
    (root/"review.json").write_text(json.dumps(dict(checks=rows,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                     n=64,seed=101,device=torch.cuda.get_device_name(),inputs=label)),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
