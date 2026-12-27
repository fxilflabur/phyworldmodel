"""Smoke-test all portable seeds on the supplied one-off demonstration; never part of a gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile
import time
import numpy as np
import torch

HERE=Path(__file__).resolve()
ROOT=HERE.parents[3]
Q=ROOT/"results/amd_v04_final17"


def check(home):
    sys.path.insert(0,str(home))
    from confirm17 import Confirmation,load
    p=load(home/"trial/public.npz")
    rows=[]
    for k in range(101,109):
        api=Confirmation(k)
        assert api.device.type=="cpu"
        for mode in ("kv","bias","blind","self"):
            api.model(17,mode)
        start=time.perf_counter()
        est=api.infer(p,home/"trial/survey")
        alt=api.infer(p,home/"trial/survey",True)
        assert np.isfinite(alt["prob"]).all() and np.isfinite(est["material"]).all()
        pos=api.roll(p,home/"trial/flex","trust",est)
        neg=api.roll(p,home/"trial/quiet","trust",est)
        prefix,series=api.parent.old.stream.read_stream(home/"base/prior/sample/observed.npz")
        sheet=api.bonds(prefix,series,"recheck",k%2==0)
        assert not any(a["violations"].any() or not np.isfinite(a["x"]).all() for a in (pos,neg,sheet))
        assert all("r"+name+"_"+str(k)+".pt" in api.modules for name in ("15_trust","16_aug"))
        assert len(api.modules)==8  # four matched support cells, FT15, FT16 and the two new heads
        assert (sheet["budget"][...,0]-sheet["budget"][...,2]).max()<.001
        rows.append(dict(seed=k,mode="XB" if k%2==0 else "X",flex=float(pos["prob"][0]),quiet=float(neg["prob"][0]),
                nodes=est["material"].shape[-1],links=alt["prob"].shape[-1],new_heads=len(api.modules),violations=0,
                elapsed_s=time.perf_counter()-start))
        print("PORTABLE",k,rows[-1],flush=True)
    return rows


def main():
    assert sys.flags.isolated and __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--record",type=Path,help="Optional new JSON file. Never overwrites an earlier result.")
    args=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    torch.set_num_threads(3)
    meta=json.loads((Q/"package.json").read_text(encoding="utf8"))
    f=args.archive/meta["name"]
    assert hashlib.sha256(f.read_bytes()).hexdigest()==meta["sha"]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        home=root/"physon-confirm"
        with zipfile.ZipFile(f) as z:
            assert all((root/k).resolve().is_relative_to(home) for k in z.namelist())
            z.extractall(root)
        values=check(home)
    if args.record:
        evidence=dict(rows=values,device="cpu",torch=str(torch.__version__),api="Confirmation",source="demo",
                threads=3,package=meta["sha"],script=hashlib.sha256(HERE.read_bytes()).hexdigest())
        with args.record.open("x",encoding="utf8",newline="") as fp:
            json.dump(evidence,fp,indent=2,allow_nan=False)
            fp.write("\n")


if __name__=="__main__":
    main()
