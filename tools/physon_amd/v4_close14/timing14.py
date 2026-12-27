"""Inspect discrete threshold and online branch differences, independently of endpoint agreement."""
import argparse
from pathlib import Path
import json
import sys
import os
import numpy as np
from portable14 import read,sha

R=Path(__file__).resolve().parents[3]/"results/amd_v04_close14"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--record",type=Path)
    args=p.parse_args()
    folder=args.archive.resolve(strict=True)
    kit=folder/"physon-fusion"
    check=read(R/"portable.json")
    info=read(R/"package.json")
    assert check["package"]==info["sha"]
    assert sha(kit/"refined14.py")==info["index"]["files"]["refined14.py"]
    sys.path.insert(0,str(kit))
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    from refined14 import Controlled
    from suite14 import load_npz,DATES
    import torch
    torch.set_num_threads(2)
    api=Controlled()
    from suite import load_camera
    sample=kit/"samples"
    prior=kit/"prior/sample"
    cases={}
    for filename,v in check["items"].items():
        if not filename.startswith("ft14_") and not v["events"]:
            continue
        target=folder/"replays"/filename
        assert sha(target)==read(R/"examples.json")["files"][filename]
        ref=load_npz(target)
        stage,source,method=target.stem.split("_",2)
        if stage=="ft14":
            state=load_npz(sample/("ft14_known.npz" if method=="known" else "ft14.npz"))
            y=api.run3(state,sample/source,"multi" if method=="joint" else method,True)
        else:
            frames=load_camera(prior if method=="clear" else sample/"jpeg65",source)
            y=api.track2(load_npz(prior/"start.npz"),*frames,source,"old" if method in ("clear","jpeg") else method)
        first=y["first"][0].astype(int)
        stamp=ref["first"][0].astype(int)
        ix=np.flatnonzero(first!=stamp)
        events=[dict(edge=int(i),cpu=int(first[i]),gpu=int(stamp[i])) for i in ix]
        row={"event_differences":events}
        if stage=="ft14":
            a=y["probabilities"][0]
            b=ref["probabilities"][0]
            row.update(gap=abs(a-b).max(1).tolist(),cpu=a.argmax(1).tolist(),gpu=b.argmax(1).tolist(),
                       changed_steps=[t for t,k in zip(DATES,a.argmax(1)!=b.argmax(1)) if k])
        print(filename,events,row.get("changed_steps"),flush=True)
        cases[filename]=row
    log=dict(program=sha(Path(__file__)),baseline=sha(R/"portable.json"),records=cases)
    if args.record:
        with args.record.open("x",encoding="utf8",newline="\n") as f:
            json.dump(log,f,sort_keys=True,indent=2,allow_nan=False)
            f.write("\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
