"""Build an isolated FT7 predictor from checked public engine files and frozen weights."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile
import numpy as np
import torch

W,S,FT,FW,WS,F6,K6,A,KA,B,KB,C,KC,D,KD=[Path(os.environ[k]) for k in (
    "W","S","FT","FW","WS","F6","K6","F7","K7","F7B","K7B","F7C","K7C","F7D","K7D")]
SEALS=("068b2d6f343a2e3dc420833555bbeb0c646e46f654accbd8b60f929c4597c325",
       "f7afe9687334784ca49f6997a13116ab092dedec6dd1d4472e4d967b3e3d5f6d",
       "1be7f69c633d21e1829d4f613ce329c316241c26747ce3cd7f56298e5d7c4b93",
       "2dc8daa320852ca7d5afd497a249e95ab537986707c4b826079578b113080865")
EXAMPLE=4507301
STAMP=2026127790


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p,v):
    with p.open("x",encoding="utf8") as f:
        json.dump(v,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


def supply(root):
    """A new example only. No independent evaluation material in the inference ZIP."""
    from core32 import Mesh
    from teacher32 import Reference
    from inputs7 import materials
    mesh=Mesh("cpu")
    pars=dict(strain_rates=np.array([.077],np.float32),ramp_times=np.array([5.1],np.float32),
              load_modes=np.array([0]),notch_xs=[1.],notch_ys=[.48],notch_lens=[.34],notch_angles=[.20],
              stiffness_scales=[1.04],crit_scales=[.737])
    d=Reference(mesh).simulate_batch([EXAMPLE],**pars)
    ab=materials([EXAMPLE],pars)
    ticks=[36,40,44,48]
    rng=np.random.default_rng(STAMP)
    seen=rng.random((1,4,1600))<.60
    noise=rng.normal(0,.0008,(1,4,1600,2)).astype("float32")
    probe=rng.random((1,4,15130))<.5
    xy=d["x"][:,::4].numpy()
    observed=np.where(seen[...,None],xy[:,ticks]+noise,0.)
    known=probe&seen[:,:,mesh.s.numpy()]&seen[:,:,mesh.d.numpy()]
    first=d["first"].numpy()
    broken=known&(first[:,None,:]<=np.array(ticks)[None,:,None]*4)
    path=root/"sample.npz"
    np.savez_compressed(path,x=xy[:,:33],first=np.where(first<=128,first,257),times=np.array(ticks),seen=seen,
                        xy=observed,known=known,broken=broken,**{k:d[k].numpy() for k in ("A","rate","ramp")})
    # Only a standalone visual evaluator outside the package can see these fields.
    truth=W/"fixture-truth.npz"
    assert not truth.exists()
    np.savez_compressed(truth,x=xy[:,32:],v=d["v"][:,128::4].numpy(),first=first,target=ab.numpy())
    return dict(sample=EXAMPLE,noise=STAMP,times=ticks,observed=int(seen.sum()),links=int(known.sum()),
                sha=sha(path),demo_reference=sha(truth))


def package():
    torch.set_num_threads(2)
    locks=[]
    for stage,h in zip((A,B,C,D),SEALS):
        f=stage/"records/lock.json"
        assert sha(f)==h
        lock=read(f)
        for name,ref in lock["programs"].items():
            assert sha(stage/name)==ref
        locks.append(lock)
    old=S.parent/"physon-v04-transformer-20261226"
    src=old/"physon-ft-cuda"
    assert sha(old/"physon-ft-v0.4-cuda.zip")=="9c59dc671b437b5a7ee80d9144c7f747ab1a4542b01a0aa295e3bc94a54875db"
    with zipfile.ZipFile(old/"physon-ft-v0.4-cuda.zip") as z:
        assert z.read("physon-ft-cuda/manifest.json")== (src/"manifest.json").read_bytes()
    manifest=read(src/"manifest.json")
    root=S/"physon-observer"
    root.mkdir()
    (root/"engine").mkdir()
    (root/"weights").mkdir()
    def take(f,name,h):
        assert sha(f)==h and not (root/name).exists()
        shutil.copyfile(f,root/name)
        assert sha(root/name)==h
    for name,h in manifest["files"].items():
        if name.startswith("engine/") or name=="mesh.npz":
            take(src/name,name,h)
    for script,stage,lock in (("observer7.py",A,locks[0]),("engine7.py",A,locks[0]),("history7.py",C,locks[2])):
        take(stage/"src"/script,"engine/"+script,lock["programs"]["src/"+script])
    for seed in range(101,109):
        for p,dest,model in (("FT2",WS,"refit_STE"),("FT6",K6,"all_ste")):
            take(dest/f"models/{model}_{seed}.pt",f"weights/core_{p}_{seed}.pt",locks[0]["prior"][p][str(seed)])
            key=f"{p}_{seed}.pt"
            take(KA/"models"/key,"weights/observer_"+key,locks[0]["weights"][key])
        key=f"Heads_{seed}.pt"
        take(KC/"models"/key,"weights/"+key,locks[2]["weights"][key])
    for name in ("stream7.py","README.txt"):
        take(W/"src"/name,name,sha(W/"src"/name))
    demo=supply(root)
    files={str(f.relative_to(root)):sha(f) for f in root.rglob("*") if f.is_file()}
    assert len([k for k in files if k.startswith("weights/")])==40
    decision=D/"records/tables/summary.json"
    summary=read(decision)
    assert summary["lock"]==SEALS[-1] and summary["violations"]==0
    recommended="HR" if all(t["approved"] for t in summary["summary"]) else "R"
    assert recommended==summary["recommended"]
    meta=dict(schema="physon-observer-ft7",files=files,policies=locks[0]["policies"],seals=SEALS,default=recommended,
              acceleration=manifest["acceleration"],decision=sha(decision),demo=demo)
    save(root/"manifest.json",meta)
    target=S/"physon-observer-ft7.zip"
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in sorted([*files,"manifest.json"]):
            z.write(root/name,"physon-observer/"+name)
    with zipfile.ZipFile(target) as z:
        assert not z.testzip() and len(z.namelist())==len(files)+1
    receipt=dict(name=target.name,size=target.stat().st_size,sha=sha(target),manifest=sha(root/"manifest.json"),
                 meta=meta,program=sha(Path(__file__)))
    save(W/"records/package.json",receipt)
    print("FT7 PACKAGE",target.name,receipt["size"],receipt["sha"],recommended,flush=True)


if __name__=="__main__":
    package()
