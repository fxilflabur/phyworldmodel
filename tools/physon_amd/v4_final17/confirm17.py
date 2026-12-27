"""Portable FT15R–17R including the unchanged earlier field17.py runtime."""
from pathlib import Path
import json
import hashlib
import argparse
import copy
import numpy as np
import torch
from field17 import FieldLab,Assay,Forecast,arr,load,output,DATES,PULSES,image

HOME=Path(__file__).resolve().parent
LOCK="9135b80b9fb79a205abd8f061a069ba79c5dafff52e93ce8a22aebc2c2fa48f4"


def verify():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    meta=json.loads((HOME/"replication.json").read_text(encoding="utf8"))
    if meta["lock"]!=LOCK or meta["schema"]!="physon-confirm-17":
        raise ValueError("Different release")
    for key,h in meta["files"].items():
        f=(HOME/key).resolve()
        if not f.is_relative_to(HOME) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError("Wrong package digest for "+key)
    return meta


class Confirmation(FieldLab):
    """Uses the original reconstruction unless the caller explicitly selects the other model."""
    def __init__(self,seed=101,device="cpu",fast=False):
        self.revision=verify()
        if seed not in self.revision["seeds"]:
            raise ValueError("Supported model seeds: 101 to 108")
        super().__init__(seed,device,fast)
        import trust17
        if not Path(trust17.__file__).resolve().is_relative_to(HOME):
            raise RuntimeError("Start in an isolated interpreter")
        self.dynamic=trust17
        self.policy=self.revision["policy"]

    def learned(self,stage):
        name=f"r{stage}_{ {15:'trust',16:'aug'}[stage]}_{self.seed}.pt"
        if name not in self.modules:
            net=self.dynamic.Trust() if stage==15 else self.decoder.InternalTransformer(self.m)
            net.load_state_dict(torch.load(HOME/"weights"/name,map_location="cpu",weights_only=True),strict=True)
            self.modules[name]=net.to(self.device).eval().requires_grad_(False)
        return self.modules[name]

    @torch.no_grad()
    def assay(self,source,enhanced=False):
        if not enhanced:
            return Assay(self,source)
        clone=copy.copy(self)
        clone.prior={k:self.tensor(np.asarray(v,dtype=np.float32)) for k,v in self.revision["prior"].items()}
        clone.code=dict(self.code)
        clone.code["16"]=self.policy["enhanced"]
        clone.model=lambda s:self.learned(16) if s==16 else self.model(s)
        return Assay(clone,source)

    @torch.no_grad()
    def infer(self,source,folder,enhanced=False):
        context=self.assay(source,enhanced)
        for t in PULSES:
            context.frame(t,*image(folder,t))
        return context.finish()

    @torch.no_grad()
    def stream(self,source,mode="local",estimate=None):
        if mode in ("trust","always","rms"):
            return Correction(self,source,mode,estimate)
        return super().stream(source,mode,estimate)

    @torch.no_grad()
    def bonds(self,prefix,sequence,mode="kv",links=True):
        if mode!="recheck":
            return super().bonds(prefix,sequence,mode,links)
        clone=copy.copy(self)
        clone.code=dict(self.code)
        clone.code["17"]=self.policy["17"]
        result=FieldLab.bonds(clone,prefix,sequence,"kv",links)
        result.update(mode=np.array(mode),budget_policy=np.asarray(self.policy["17"]))
        return result


class Correction(Forecast):
    def __init__(self,api,source,mode,estimate):
        if estimate is None:
            raise ValueError("Supply the initial internal estimate")
        public=api.hidden_state(source)
        g=api.geometry
        if not np.array_equal(estimate["core"],arr(g.core)) or not np.array_equal(estimate["edges"],arr(g.edges)):
            raise ValueError("Mismatched inferred topology")
        if estimate["absent"].dtype!=np.bool_:
            raise ValueError("A Boolean initial state for each link is required")
        mat=dict(material=api.tensor(estimate["material"]),absent=api.tensor(estimate["absent"],torch.bool))
        self.pipe=api.dynamic.Adaptive(g,api.rig,api.parent.network(10),public,mat,api.model(15),api.learned(15),
                              api.policy["15"],mode,api.policy["rms"])
        self.material=self.pipe.material
        self.api,self.n,self.mode,self.closed=api,len(public["x"]),mode,False

    @torch.no_grad()
    def frame(self,step,rgb,depth):
        result=super().frame(step,rgb,depth)
        if self.pipe.active is not None:
            result.update(active=arr(self.pipe.active),prob=arr(self.pipe.prob),rms=arr(self.pipe.rms))
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    p.add_argument("--seed",default=101,type=int)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--which",choices=("quiet","flex","X","XB"),default="flex")
    p.add_argument("--enhanced",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(max(args.threads,1))
    api=Confirmation(args.seed,args.device)
    if args.which in ("X","XB"):
        prefix,series=api.parent.old.stream.read_stream(HOME/"base/prior/sample/observed.npz")
        y=api.bonds(prefix,series,"recheck",args.which=="XB")
    else:
        d=load(HOME/"trial/public.npz")
        estimate=api.infer(d,HOME/"trial/survey",args.enhanced)
        y=api.roll(d,HOME/"trial"/args.which,"trust",estimate)
        y.update(inferred=estimate["material"],missing_probability=estimate["prob"],enhanced=args.enhanced)
        print("Trust probability",y["prob"],"active",y["active"])
    output(args.out,y)
    print("Saved",args.out,y["x"].shape,"violations",y["violations"])


if __name__=="__main__":
    main()
