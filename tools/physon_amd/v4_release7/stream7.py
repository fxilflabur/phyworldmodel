"""Standalone FT7 API, with causal start(), advance(), observe() and result()."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys
from pathlib import Path
import argparse
import hashlib
import json
from dataclasses import replace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
FIELDS={"x","first","rate","ramp","A"}
EXTRA={"times","xy","seen","known","broken"}
DATES=(36,40,44,48)
MODES=("OPEN","K","N","I","M","R","IR","Z","C","Q","LAST","L","T","G","H","HR","GR","LAST-HR")


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root=ROOT):
    root=Path(root).resolve()
    index=json.loads((root/"manifest.json").read_text(encoding="utf8"))
    if index.get("schema")!="physon-observer-ft7":
        raise ValueError("Unexpected release")
    for k,h in index["files"].items():
        path=(root/k).resolve()
        if not path.is_relative_to(root) or not path.is_file() or checksum(path)!=h:
            raise ValueError("File integrity error: "+k)
    return index


def check_prefix(prefix):
    if set(prefix)!=FIELDS:
        raise ValueError("Use only x, first, A, rate, ramp. No velocity, damage or future truth.")
    x=prefix["x"]
    if x.ndim!=4 or not 1<=len(x)<=64:
        raise ValueError("Use a batch of 1 to 64 independent cases")
    b=len(x)
    for k,shape in dict(x=(b,33,1600,2),first=(b,15130),A=(b,2,2),rate=(b,),ramp=(b,)).items():
        a=prefix[k]
        if a.shape!=shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError(f"Expected finite {k} with shape {shape}")
    t=prefix["first"]
    if t.dtype.kind not in "iu" or not (((t>=0)&(t<=128))|(t==257)).all():
        raise ValueError("Use only observed breaks up to substep 128 and sentinel 257")
    if np.any(prefix["ramp"]<=0):
        raise ValueError("ramp must be positive")
    return b


def read_stream(path):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=FIELDS|EXTRA:
            raise ValueError("Unexpected or missing stream keys")
        prefix={k:z[k] for k in FIELDS}
        b=check_prefix(prefix)
        times=z["times"]
        if times.ndim!=1 or times.dtype.kind not in "iu" or len(times)>4 or not np.isin(times,DATES).all():
            raise ValueError("Invalid sample times")
        t=times.tolist()
        if t!=sorted(set(t)):
            raise ValueError("Samples must be strictly chronological")
        data={k:z[k] for k in EXTRA-{"times"}}
        for k,v in data.items():
            if v.shape[:2]!=(b,len(t)):
                raise ValueError("Mismatched batch or time for "+k)
        samples=[dict(frame=int(f),**{k:v[:,j] for k,v in data.items()}) for j,f in enumerate(t)]
        return prefix,samples


def route(name,policy):
    if name not in MODES:
        raise ValueError("Invalid path")
    if name=="LAST-HR":
        return "LAST",replace(policy,stiffness=0.)
    if name in ("R","C","Q","GR","HR"):
        if name=="C":
            policy=replace(policy,cut=2.,missed=0.)
        if name=="Q":
            policy=replace(policy,failure=0.)
        return "RISK",policy
    if name in ("IR","Z"):
        return ("I" if name=="IR" else "RESET"),replace(policy,stiffness=0.)
    return ("M" if name in ("L","T","G","H") else name),policy


class Predictor:
    def __init__(self,root=ROOT,parent="FT2",seed=101,mode=None,device="cpu",fast=False):
        if not __debug__:
            raise RuntimeError("Do not disable physical checks with -O")
        if parent not in ("FT2","FT6") or seed not in range(101,109):
            raise ValueError("Select an archived prior and seed 101..108")
        self.root=Path(root).resolve()
        self.index=verify(self.root)
        if mode is None:
            mode=self.index["default"] if parent=="FT2" else "R"
        extra=mode in ("L","T","G","H","GR","HR","LAST-HR")
        if mode not in MODES or (extra and parent!="FT2"):
            raise ValueError("Unknown or unavailable observer")
        if device not in ("cpu","cuda") or (fast and device!="cuda"):
            raise ValueError("Use cpu, cuda or cuda with fast=True")
        if device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.device=torch.device(device)
        lib=self.root/"engine"
        if str(lib) not in sys.path:
            sys.path.insert(0,str(lib))
        import core32,transformer4,physics4,world4,engine7,observer7,history7
        for module in (core32,transformer4,physics4,world4,engine7,observer7,history7):
            if Path(module.__file__).resolve().parent!=lib:
                raise RuntimeError("Use a new Python process for the isolated release")
        world4.strict()
        if device=="cpu":
            torch.set_num_threads(min(4,torch.get_num_threads()))
        self.impl,self.sensor=engine7,observer7
        with np.load(self.root/"mesh.npz",allow_pickle=False) as z:
            self.mesh=physics4.prepare_mesh(core32.Mesh(device,{k:z[k] for k in ("src","dst","x0","rest")}))
        def load(net,key):
            w=torch.load(self.root/"weights"/key,weights_only=True,map_location="cpu")
            net.load_state_dict(w,strict=True)
            return net.eval().requires_grad_(False).to(self.device)
        self.core=load(transformer4.FullTransformer("C"),f"core_{parent}_{seed}.pt")
        self.fast=bool(fast)
        if fast:
            import triton,chunked,fast_impl,fused4,compare_fast
            config=self.index["acceleration"]
            actual=[torch.cuda.get_device_name(),str(torch.__version__),str(torch.version.cuda),str(triton.__version__)]
            if actual!=config["environment"]:
                raise RuntimeError("Unsupported accelerated runtime. Use the portable implementation.")
            if any(Path(k.__file__).resolve().parent!=lib for k in (chunked,fast_impl,fused4,compare_fast)):
                raise RuntimeError("Unexpected external kernel library")
            self.core=chunked.chunked(self.core,config["configuration"],config["batch64"])
        self.obs=load(observer7.Observer(),f"observer_{parent}_{seed}.pt")
        if extra:
            branch={"GR":"G","HR":"H","LAST-HR":"H"}.get(mode,mode)
            heads=load(history7.Heads(),f"Heads_{seed}.pt")
            self.obs=history7.Enhanced(self.obs,heads.heads[branch],branch).eval()
        self.path,self.config=route(mode,engine7.Policy(**self.index["policies"][parent]))
        self.parent,self.seed,self.mode=parent,seed,mode
        self.world=None

    def tensor(self,x,dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(x),device=self.device,dtype=dtype).clone()

    @torch.no_grad()
    def start(self,prefix):
        b=check_prefix(prefix)
        if self.fast and b!=64:
            raise ValueError("FT7 fast mode has only been validated at batch 64")
        self.b=b
        d={k:self.tensor(v,torch.int16 if k=="first" else torch.float32) for k,v in prefix.items()}
        d["axis"]=torch.einsum("nj,bkj->bnk",self.mesh.ref,d["A"])
        self.world=self.impl.World(self.mesh,self.core,self.obs,*self.sensor.prior_view(d),self.path,self.config)
        return self

    def ready(self):
        if self.world is None:
            raise RuntimeError("Call start(prefix) first")
        return self.world

    @torch.no_grad()
    def advance(self,frame):
        if isinstance(frame,bool) or not isinstance(frame,(int,np.integer)):
            raise ValueError("Expected an integer frame")
        self.ready().advance(int(frame))
        return self

    @torch.no_grad()
    def observe(self,frame,xy,seen,known=None,broken=None):
        w=self.ready()
        if frame not in DATES or xy.shape!=(self.b,1600,2) or seen.shape!=(self.b,1600):
            raise ValueError("Bad observation time or shape")
        if seen.dtype!=np.bool_ or xy.dtype.kind not in "fiu":
            raise ValueError("Expected a boolean visibility mask and numeric positions")
        if known is None and broken is None:
            known=broken=np.zeros((self.b,15130),dtype=bool)
        for x in (known,broken):
            if x is None or x.shape!=(self.b,15130) or x.dtype!=np.bool_:
                raise ValueError("Expected two boolean link masks or neither")
        point=np.where(seen[...,None],xy,0.)
        pkt=self.sensor.Packet(int(frame),self.tensor(seen,torch.bool),self.tensor(point),
                               self.tensor(known,torch.bool),self.tensor(broken,torch.bool))
        w.observe(pkt)
        return self

    @torch.no_grad()
    def result(self):
        w=self.ready()
        y=w.output()
        def cpu(x):
            return x.detach().cpu().numpy().copy()
        out=dict(x=cpu(y["x"]),v=cpu(y["v"]),frames=np.arange(32,w.frame+1),first=cpu(y["first"]),
                 cause=cpu(y["cause"]),live=cpu(y["first"]>4*w.frame),risk=cpu(y["cum"]),
                 posterior=cpu(w.posterior),count=cpu(w.evidence),violations=cpu(y["violations"]),
                 residual=cpu(y["residual"]),mode=np.array(self.mode),parent=np.array(self.parent),
                 seed=np.array(self.seed),updates=np.array([log[0] for log in w.logs],dtype=int))
        if w.logs:
            for name,pos in (("pre_x",2),("pre_v",3),("materials",6),("observations",8)):
                out[name]=cpu(torch.stack([z[pos] for z in w.logs],1))
        return out

    def predict(self,prefix,samples):
        self.start(prefix)
        prev=32
        for packet in samples:
            f=packet["frame"]
            if f not in DATES or f<=prev:
                raise ValueError("Invalid observation order")
            prev=f
            if self.mode=="OPEN" or (self.mode in ("LAST","LAST-HR") and f!=48):
                continue
            self.advance(f)
            self.observe(**packet)
        self.advance(64)
        return self.result()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--input",type=Path,default=ROOT/"sample.npz")
    parser.add_argument("--mode",choices=MODES)
    parser.add_argument("--parent",choices=["FT2","FT6"],default="FT2")
    parser.add_argument("--seed",type=int,choices=range(101,109),default=101)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--fast",action="store_true")
    parser.add_argument("--positions-only",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.check:
        meta=verify()
        print("PASS",meta["schema"],len(meta["files"]),"files verified")
        return
    prefix,samples=read_stream(args.input)
    if args.positions_only:
        for p in samples:
            p.pop("known")
            p.pop("broken")
    chosen=args.mode or (verify()["default"] if args.parent=="FT2" else "R")
    dest=args.output or Path(f"FT7_{args.parent}_{args.seed}_{chosen}"+("_X" if args.positions_only else "_XB")+".npz")
    if dest.exists():
        raise FileExistsError(dest)
    model=Predictor(ROOT,args.parent,args.seed,args.mode,args.device,args.fast)
    y=model.predict(prefix,samples)
    with dest.open("xb") as handle:
        np.savez_compressed(handle,**y)
    print("Saved",dest,"frames",y["frames"][0],y["frames"][-1],"observations",y["updates"].tolist())
    print("New breaks by cause",[(y["cause"]==i).sum(1).tolist() for i in (1,2,3)])
    print("Physical violations",y["violations"].tolist())


if __name__=="__main__":
    main()
