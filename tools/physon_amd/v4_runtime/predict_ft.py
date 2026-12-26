"""Standalone causal FT1/FT2 inference. Requires the verified model release directory."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import numpy as np

# The deterministic CUDA workspace must be selected before the first CUDA operation.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch

HOME=Path(__file__).resolve().parent
FIELDS={"x","damage","first","A","rate","ramp"}
DIMS={"x":(1600,2),"damage":(15130,)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_bundle(root=HOME):
    root=Path(root).resolve()
    p=root/"manifest.json"
    if not p.is_file():
        raise FileNotFoundError("Extract the full release, including manifest.json and weights/")
    manifest=json.loads(p.read_text(encoding="utf8"))
    if manifest.get("schema")!="physon-ft-v0.4":
        raise ValueError("Wrong model format")
    for key,h in manifest["files"].items():
        path=(root/key).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path)!=h:
            raise ValueError(f"Release checksum mismatch: {key}")
    return manifest


def read_case(path):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=FIELDS:
            raise ValueError("Only x, damage, first, A, rate and ramp are allowed")
        return {k:z[k] for k in FIELDS}


def validate(case):
    if set(case)!=FIELDS:
        raise ValueError("Unexpected feature or missing public field")
    x=case["x"]
    if x.ndim!=4 or x.shape[1] not in (20,33) or not 1<=x.shape[0]<=64:
        raise ValueError("Use 1..64 scenes, 20 or 33 observed frames including frame zero")
    b,frames=x.shape[:2]
    at=4*(frames-1)
    shapes=dict(x=(b,frames,1600,2),damage=(b,frames,15130),first=(b,15130),A=(b,2,2),rate=(b,),ramp=(b,))
    for key,shape in shapes.items():
        arr=case[key]
        if arr.shape!=shape or arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
            raise ValueError(f"Invalid {key}: expected finite {shape}")
    if np.any(case["ramp"]<=0):
        raise ValueError("ramp must be positive")
    first=case["first"]
    if first.dtype.kind not in "iu" or not (((first>=0)&(first<=at))|(first==257)).all():
        raise ValueError("Use known failure substeps and 257 for every surviving bond")
    damage=case["damage"]
    if (damage<0).any() or (damage>1).any() or (np.diff(damage.astype(np.float32),axis=1)<-1.e-6).any():
        raise ValueError("Damage must be monotone in [0,1]")
    dead=first[:,None,:]<=4*np.arange(frames)[None,:,None]
    if not np.all(damage[dead]==1.):
        raise ValueError("A removed bond must remain fully damaged")
    return at


class Predictor:
    def __init__(self,root=HOME,stage="ft2",seed=101,device="cpu"):
        if not __debug__:
            raise RuntimeError("The physical checks require Python without -O")
        root=Path(root).resolve()
        self.index=inspect_bundle(root)
        if stage not in ("ft1","ft2") or seed not in range(101,117):
            raise ValueError("Unknown model")
        if device not in ("cpu","cuda"):
            raise ValueError("Choose cpu or cuda")
        if device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.stage,self.seed,self.device=stage,seed,torch.device(device)
        if device=="cpu":
            torch.set_num_threads(min(torch.get_num_threads(),4))
        lib=root/"engine"
        sys.path.insert(0,str(lib))
        import core32,physics4,transformer4,world4
        for mod in (core32,physics4,transformer4,world4):
            if Path(mod.__file__).resolve().parent!=lib:
                raise RuntimeError("Use a fresh Python process for the standalone package")
        self.engine=world4
        self.engine.strict()
        with np.load(root/"mesh.npz",allow_pickle=False) as a:
            raw={k:a[k] for k in ("x0","src","dst","rest")}
        self.mesh=physics4.prepare_mesh(core32.Mesh(device,raw))
        p=root/"weights"/f"{stage}_{seed}.pt"
        state=torch.load(p,weights_only=True,map_location="cpu")
        self.net=transformer4.FullTransformer("C")
        self.net.load_state_dict(state,strict=True)
        self.net.requires_grad_(False).eval().to(device)
        self.settings=self.index["controls"][stage][str(seed)]

    @torch.no_grad()
    def predict(self,case,record_only=False):
        at=validate(case)
        def tensor(key,kind=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(case[key]),dtype=kind,device=self.device)
        obs=dict(x=tensor("x"),damage=tensor("damage",torch.float16),first=tensor("first",torch.int16))
        A=tensor("A")
        drive=dict(A=A,axis=torch.einsum("nj,bkj->bnk",self.mesh.ref,A),rate=tensor("rate"),ramp=tensor("ramp"))
        option=self.settings[str(at)]
        result=self.engine.forecast(self.mesh,self.net,obs,drive,at,limit=option["limit"],commit=not record_only)
        risk=-torch.expm1(-option["scale"]*result["cum"][:,-1])
        physical=obs["first"] if record_only else result["first"]
        return dict(x=result["x"][:,::4].cpu().numpy(),v=result["v"][:,::4].cpu().numpy(),
                    frames=np.arange(at//4,65),first=result["first"].cpu().numpy(),
                    live_end=(physical>256).cpu().numpy(),probability=risk.cpu().numpy(),
                    residuals=result["residual"].cpu().numpy(),violations=result["violations"].cpu().numpy(),
                    stage=np.array(self.stage),seed=np.array(self.seed),origin=np.array(at//4),
                    record_only=np.array(record_only),limit=np.array(option["limit"]),scale=np.array(option["scale"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HOME)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--demo",type=int,choices=[19,32],default=19)
    p.add_argument("--stage",choices=["ft1","ft2"],default="ft2")
    p.add_argument("--seed",type=int,choices=range(101,117),default=101)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--record-only",action="store_true")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.check:
        checked=inspect_bundle(a.root)
        print("PASS",checked["schema"],len(checked["files"]),"verified files")
        return
    path=a.input or a.root/f"example_{a.demo}.npz"
    case=read_case(path)
    at=validate(case)
    dest=a.output or Path(f"forecast_{a.stage}_{a.seed}_{at//4}"+("_record" if a.record_only else "")+".npz")
    if dest.exists():
        raise FileExistsError(f"Choose a new --output; file exists: {dest}")
    net=Predictor(a.root,a.stage,a.seed,a.device)
    out=net.predict(case,record_only=a.record_only)
    with dest.open("xb") as f:
        np.savez_compressed(f,**out)
    n=((out["first"]>at)&(out["first"]<=256)).sum(axis=1)
    print("Saved",dest,"frames",at//4,"through 64, predicted events",n.tolist(),"violations",out["violations"].tolist())


if __name__=="__main__":
    main()
