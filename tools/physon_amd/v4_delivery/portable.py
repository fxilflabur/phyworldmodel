"""Replay non-test examples from the packaged CLI. Report cross-device deltas separately."""
import argparse
import hashlib
import os
import sys
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
R=ROOT/"results/amd_v04_delivery"
TRIALS=((8,"LATCH",("revised.py","--policy","LATCH")),
        (9,"VD",("suite.py","--mode","VD","--video","sample/camera.mkv")),
        (9,"VDR",("revised.py","--policy","LATCH","--video","sample/camera.mkv")),
        (10,"multi",("suite.py","--body","multi")))


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    import torch
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--record",type=Path,help="write a new local comparison, without replacing the original")
    p.add_argument("--threads",type=int,choices=(1,2,4),default=2)
    a=p.parse_args()
    root=a.archive.resolve(strict=True)
    kit=root/"physon-lab"
    pkg=read(R/"package.json")
    manifest=read(R.parent/"amd_v04_wavekit/package.json")["meta"]
    for name,h in {**manifest["files"],**pkg["index"]["files"],"revision.json":pkg["revision"]}.items():
        assert sha(kit/name)==h,name
    cfg=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),
             OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    cfg.pop("PYTHONPATH",None)
    log=dict(package=pkg["sha"],program=sha(Path(__file__)),os=platform.system(),python=platform.python_version(),
             torch=str(torch.__version__),numpy=np.__version__,threads=a.threads,seed=101,device="cpu",trials={})
    with TemporaryDirectory(prefix="physon-") as name:
        for stage,code,command in TRIALS:
            key=f"ft{stage}/{code}.npz"
            target=root/"examples"/key
            assert sha(target)==read(R/"examples.json")["files"][key]
            out=Path(name)/(code+".npz")
            subprocess.run([sys.executable,"-B","-X","utf8",*command,"--stage",f"ft{stage}","--output",str(out)],
                           cwd=kit,env=cfg,stdout=subprocess.DEVNULL,check=True)
            with np.load(out,allow_pickle=False) as got,np.load(target,allow_pickle=False) as ref:
                assert got["x"].shape==ref["x"].shape and got["first"].shape==ref["first"].shape
                assert not got["violations"].any() and np.isfinite(got["x"]).all() and np.isfinite(got["v"]).all()
                step=160 if stage==10 else 256
                changed=np.flatnonzero(got["first"][0]!=ref["first"][0])
                switches=((got["first"]<=step)!=(ref["first"]<=step))
                events=[dict(edge=int(i),cpu=int(got["first"][0,i]),gpu=int(ref["first"][0,i])) for i in changed]
                if "cause" in ref:
                    for item in events:
                        i=item["edge"]
                        item.update(cause_cpu=int(got["cause"][0,i]),cause_gpu=int(ref["cause"][0,i]))
                        if "confidence_history" in ref:
                            item.update(last_q_cpu=float(got["confidence_history"][0,-1,i]),
                                        last_q_gpu=float(ref["confidence_history"][0,-1,i]))
                row=dict(max_x=float(abs(got["x"]-ref["x"]).max()),max_v=float(abs(got["v"]-ref["v"]).max()),
                         end_mean=float(np.linalg.norm(got["x"][:,-1]-ref["x"][:,-1],axis=-1).mean()),
                         bonds=int(got["first"].size),changed=events,terminal_changes=int(switches.sum()),
                         violations=int(got["violations"].sum()),example=sha(target))
                for k in ("seen","released"):
                    if k in ref:
                        row[k+"_changes"]=int((got[k]!=ref[k]).sum())
                log["trials"][code]=row
                print(code,"max position delta",row["max_x"],"event changes",events[:8],"end mismatch",row["terminal_changes"],flush=True)
    if a.record:
        with a.record.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(log,stream,indent=2,sort_keys=True,allow_nan=False)
            stream.write("\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
