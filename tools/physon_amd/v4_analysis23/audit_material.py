"""Diagnostic material interpolation and extrapolation check. Read only the eight frozen FT10 networks."""
import sys,os
from pathlib import Path
import torch
P=Path(os.environ["FT_ROOT"])/"bundles/3e6234ccf4032420"
sys.path.insert(0,str(P))
from common import ROOT,RECEIPT,runtime,solid,write,sha,SEEDS,numpy
import numpy as np


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    app=runtime(101,"cpu")
    from bodies10 import truth_table
    rng=np.random.default_rng(2026122926)
    n=2048
    cases=rng.uniform([[.04,.66],[.72,.22]],[[.25,.96],[.96,.50]],size=(n,2,2)).astype(np.float32)
    independent=rng.uniform(.03,.97,size=(n,2,2)).astype(np.float32)
    sky=np.load(ROOT/"private/skywalk.npz")["materials"]
    metrics=dict(sky=sky[0].tolist(),reference=truth_table(torch.tensor(sky))[0].tolist(),seeds={})
    for seed in SEEDS:
        api=app if seed==101 else runtime(seed,"cpu")
        net=solid(api)
        detail={"material":numpy(net.encode(torch.tensor(sky))[0]).tolist()}
        for label,batch in (("sky",sky),("original_range",cases),("independent",independent)):
            x=torch.tensor(batch)
            ref=truth_table(x)
            delta=(net.encode(x)-ref).abs()/ref
            detail[label]=dict(mean=numpy(delta.mean((0,1))).tolist(),end=numpy(delta.amax((0,1))).tolist())
        metrics["seeds"][seed]=detail
    write(RECEIPT/"materials.json",metrics)
    for k in ("sky","original_range","independent"):
        print(k,np.mean([q[k]["mean"] for q in metrics["seeds"].values()],0))
    print("reference",metrics["reference"])
    print("FT10",np.array([q["material"] for q in metrics["seeds"].values()]).mean(0))


if __name__=="__main__":
    main()
