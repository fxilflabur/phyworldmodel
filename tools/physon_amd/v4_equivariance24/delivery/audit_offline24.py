"""Run the extracted releases, starting with actual surface observations, in separate CPU interpreters."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np


def load(p):
    with np.load(p,allow_pickle=False) as z:
        return dict(z)


def check_case(folder,samples,out,seed,method,key):
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="2")
    top=folder/"FT24"
    sub=folder/"FT25"
    case=out/f"{seed}_{method}_{key}"
    case.mkdir()
    def call(root,program,*args,accepted=True):
        cmd=[sys.executable,"-B",program,*[str(v) for v in args]]
        p=subprocess.run(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if (p.returncode==0)!=accepted:
            raise RuntimeError((case.name,p.stdout[-1600:]))
        return p.stdout
    def source(name,task,opts):
        path=case/(name+".npz")
        call(top,"ft24.py","--seed",seed,"--method",method,"--task",task,"--out",path,*opts)
        return load(path)
    state,history=case/"state.npz",case/"history.npz"
    obs=["--sample",key]
    prefix=source("state","save",[*obs,"--ft25",sub,"--history",history])
    h=load(history)
    assert int(prefix["time"])==80 and h["source"]==prefix["digest"]
    assert np.array_equal(h["frames"],np.arange(8,80,8))
    def future(target,without=False):
        path=case/(target+".npz")
        call(sub,"portable_m.py","--state",state,"--history",history,"--output",path,*(["--free"] if without else []))
        return load(path)
    y,free=future("loaded"),future("free",True)
    assert all(np.array_equal(y[k],free[k]) for k in ("anchor","state_x","state_v","parent","mass"))
    assert np.array_equal(y["anchor"],prefix["s_first"][:,y["parent"]])
    for r in (y,free):
        assert r["x"].shape[1]==20 and r["residual"].max()<2.e-5 and not r["violations"].any()
        old=r["anchor"]<=80
        assert np.array_equal(r["first"][old],r["anchor"][old])
    stats=dict(seed=seed,method=method,key=key,
               from_points=int(y["old"]),to_points=int(y["after"]),events=len(h["frames"]),
               delta_action=float(np.linalg.norm(y["x"]-free["x"],axis=-1).mean()),
               residual=float(max(y["residual"].max(),free["residual"].max())),
               relative_kinetic=float(y["switch_kinetic"].max()))
    assert stats["delta_action"]>1.e-5 and stats["relative_kinetic"]<=2.e-6
    if seed==101:
        pred=source("predict","predict",obs)
        resume=source("reverse","exchange",["--input",state])
        for field in ("x","v","energy"):
            assert np.array_equal(resume[field],pred[field][:,21:])
        for field in ("jumps","first","hit","correction","residual","work","impulse"):
            assert np.array_equal(resume[field],pred[field])
        assert pred["jumps"].shape==(1,2,3) and np.array_equal(pred["jump_step"],[80,112])
        assert np.array_equal(pred["step"][21:],resume["step"])
        stats["resume_exact"]=True
        assert np.array_equal(pred["x"][:,2:20:2,:int(y["old"])],h["x"])
        f=samples/("tracks_"+key+".npz")
        if f.exists():
            with np.load(f,allow_pickle=False) as z:
                for k,compare in (("prob","posterior"),("x","x"),("gap","gaps")):
                    stats["gpu_"+k]=float(np.abs(z[method+"_"+k][0,0]-pred[compare][0]).max())
                stats["different_first"]=int((z[method+"_first"][0,0]!=pred["first"][0]).sum())
        if key=="long":
            h["v"][0,0,0,1]+=.01
            bad=case/"corrupt.npz"
            np.savez_compressed(bad,**h)
            msg=call(sub,"portable_m.py","--state",state,"--history",bad,"--output",case/"invalid.npz",accepted=False)
            assert "invalid causal history" in msg and not (case/"invalid.npz").exists()
            stats["tampering_rejected"]=True
    return stats


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    folder,samples,out=[Path(x).resolve() for x in sys.argv[1:4]]
    out.mkdir()
    jobs=[(101,m,k) for m in ("refined","set") for k in ("trio","long","tie","base")]
    jobs.extend([(s,"refined",k) for s,k in [(102,"trio"),(103,"long"),(104,"five"),(104,"aliases")]])
    def work(args):
        r=check_case(folder,samples,out,*args)
        print("CHECK",r,flush=True)
        return r
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        stats=list(pool.map(work,jobs))
    data=dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),trials=stats)
    with (out/"receipts.json").open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
