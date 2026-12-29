"""Separate state portability from re-running the inverse model on another device."""
from pathlib import Path
import os,sys
import json,hashlib
import numpy as np


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="2")
    distribution,samples,output=map(lambda p:Path(p).resolve(),sys.argv[1:4])
    sys.path.insert(0,str(distribution))
    from ft24 import Engine
    engine=Engine(101)
    engine.torch.set_num_threads(2)
    rows=[]
    for name in ("base","cross","tie","trio","quad","long"):
        with np.load(samples/f"checkpoint_{name}.npz",allow_pickle=False) as z:
            ckpt=dict(z)
        initial=engine.restore(ckpt,False)
        renamed=engine.restore(ckpt,True)
        diffs={key:int((initial[key]!=renamed[key]).sum()) for key in initial}
        n=len(initial["x"])
        row=dict(key=name,examples=n,renamed=diffs)
        with np.load(samples/f"tracks_{name}.npz",allow_pickle=False) as z:
            truth=z["refined_x"][:,:,21:].reshape(initial["x"].shape)
            events=z["refined_first"].reshape(initial["first"].shape)
            assert n==2*len(z["orders"])
            at_risk=ckpt["s_first"]>80
            assert np.array_equal(events[~at_risk],initial["first"][~at_risk])
            dx=abs(truth-initial["x"])
            changed=(events!=initial["first"])
            row.update(position_max=float(dx.max()),mean_l2=float(np.linalg.norm(dx,axis=-1).mean()),
                       changed_first=int(changed.sum()),changed_specimens=int(changed.any(1).sum()),
                       changed_twins=int(changed.any(1).reshape(2,-1).any(1).sum()),
                       first_time_delta=float(abs(events-initial["first"]).max()),
                       anchor_preserved=True,combined_repeats=n//2)
        rows.append(row)
        print("CPU STATE",name,n,row["changed_first"],row["position_max"],sum(diffs.values()),flush=True)
    data=dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),trials=rows)
    with output.open("x",encoding="utf8") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
