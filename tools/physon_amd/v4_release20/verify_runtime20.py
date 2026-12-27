"""Independent release-runtime smoke test. No evaluation sources are imported."""
import json
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
from tempfile import TemporaryDirectory
import zipfile
import torch
import time
import argparse

F=Path(__file__).resolve().parents[3]/"results/amd_v04_release20"


def verify(home,all_seeds):
    sys.path.insert(0,str(home))
    from revision20 import FollowUp,arrays,read_packet,ACTIONS,DATES,checksum
    records=[]
    example=home/"example"
    p=arrays(example/"public.npz")
    sample=home/"first/sample20/long"
    start=arrays(sample/"public.npz")
    for seed in (range(101,109) if all_seeds else [101]):
        clock=time.perf_counter()
        api=FollowUp(seed)
        estimator=api.primary.parent.infer(p,example/"survey")
        clean=api.track(p,estimator)
        public=api.track(p,estimator)
        for t in DATES:
            ref=clean.frame(t,*read_packet(example/"still",t))
            state=public.frame(t,*read_packet(example/"late",t))
            if t<89:
                for k in ("x","v","first","monitor"):
                    np.testing.assert_array_equal(ref[k],state[k])
        a,b=clean.finish(),public.finish()
        assert not a["violations"].any() and not b["violations"].any()
        assert "terminal" in a and "terminal" in b
        z=api.infer(start,(8,5,5),sample/"survey")
        key=checksum(z)
        assert key==str(z["digest"]) and len(z["ids"])==54
        for mode in (("notch",) if all_seeds else ACTIONS):
            y=api.fork(z,mode)
            assert not y["violations"].any() and key==str(y["parent_digest"])==checksum(z)
            assert y["x"].shape==(1,41,231 if mode=="notch" else 236,3)
        if not all_seeds:
            try:
                api.fork(dict(z,material=z["material"]*.9),"twist")
            except ValueError:
                pass
            else:
                raise AssertionError("Modified field accepted")
            for variant in ("original","material","links"):
                test=api.infer(start,(8,5,5),sample/"survey",variant)
                if variant=="material":
                    np.testing.assert_array_equal(test["material"],z["material"])
                if variant=="links":
                    np.testing.assert_array_equal(test["prob"],z["prob"])
        prefix,seq=api.primary.parent.parent.old.stream.read_stream(home/"first/earlier/base/prior/sample/observed.npz")
        sheet=api.sheet(prefix,seq,links=(seed%2==0))
        assert not sheet["violations"].any() and str(sheet["mode"])==api.policy["chosen"]
        assert (sheet["allowance"][...,0]-sheet["allowance"][...,1]).max()<=.001
        assert not (sheet["post_force"]*(sheet["first"][:,None]<=np.arange(192,256)[None,:,None])).any()
        if not all_seeds:
            altered=[dict(q,known=np.ones_like(q["known"]),broken=np.ones_like(q["broken"])) for q in seq]
            x=api.sheet(prefix,altered,False)
            np.testing.assert_array_equal(sheet["post_loss"],x["post_loss"])
            np.testing.assert_array_equal(sheet["x"],x["x"])
        assert set(api.modules)=={"A","B"}
        rec=dict(seed=seed,scenario="XB" if seed%2==0 else "X",terminal=float(b["terminal"][0,0]),
                 changed=int(b["terminal"][0,1]),quiet=float(a["terminal"][0,0]),digest=key,violations=0,
                 elapsed_s=time.perf_counter()-clock)
        print("PORTABLE",rec,flush=True)
        records.append(rec)
    return records


if __name__=="__main__":
    assert __debug__ and sys.flags.isolated
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--all",action="store_true")
    p.add_argument("--out",type=Path)
    opt=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    torch.set_num_threads(3)
    meta=json.loads((F/"package.json").read_text(encoding="utf8"))
    f=opt.folder/meta["name"]
    assert hashlib.sha256(f.read_bytes()).hexdigest()==meta["sha"]
    with TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        home=root/"physon-followup"
        with zipfile.ZipFile(f) as src:
            assert all((root/k).resolve().is_relative_to(home) for k in src.namelist())
            src.extractall(root)
        out=verify(home,opt.all)
    if opt.out:
        assert opt.all
        with opt.out.open("x",encoding="utf-8",newline="") as f:
            json.dump(dict(device="cpu",threads=3,source="demo",package=meta["sha"],rows=out,
                     script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),f,indent=2,allow_nan=False)
            f.write("\n")
