"""Physon FT15–17 offline inference. Public measurements and priors only."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

HOME=Path(__file__).resolve().parent
SEAL="e3c39c575fa8527e48e970d8a21b93937c6a523b6f60d9b4a12fb7474d6b462f"
DATES=(8,20,32,44,56,68,80,96)
PULSES=(20,44,68,96)


def verify():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    data=json.loads((HOME/"index.json").read_text(encoding="utf8"))
    if data["lock"]!=SEAL or data["schema"]!="physon-v04-field":
        raise ValueError("Different release")
    for name,h in data["files"].items():
        p=(HOME/name).resolve()
        if not p.is_relative_to(HOME) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError("Failed integrity check on "+name)
    return data


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def output(path,values):
    with Path(path).open("xb") as f:
        np.savez_compressed(f,**values)


def arr(z):
    return z.detach().cpu().numpy().copy()


def image(path,step):
    with np.load(Path(path)/f"camera_{step:03d}.npz",allow_pickle=False) as z:
        return z["rgb"],z["depth"]


class FieldLab:
    def __init__(self,seed=101,device="cpu",fast=False):
        self.meta=verify()
        self.code=self.meta["settings"]
        self.seed=seed
        sys.path[:0]=[str(HOME/"base"),str(HOME/"model")]
        import suite14
        self.parent=suite14.Fusion(seed,device,fast)
        self.motion=suite14.Gain(self.parent.network(13),self.parent.settings["velocity"])
        self.rig=self.parent.rig
        self.m=self.parent.mesh
        self.device=self.m.ref.device
        self.tensor=self.parent.old.tensor
        import matter16,local15,probe16,inverse16,support17
        for module in (suite14,matter16,local15,probe16,inverse16,support17):
            if not Path(module.__file__).resolve().is_relative_to(HOME):
                raise RuntimeError("An external research module is loaded. Use a fresh interpreter.")
        self.geometry=matter16.Interior(self.m)
        self.point=local15
        self.pulse=probe16
        self.decoder=inverse16
        self.sheet=support17
        self.prior={k:self.tensor(np.asarray(v,dtype=np.float32)) for k,v in self.meta["prior"].items()}
        self.modules={}

    def model(self,stage,mode=None):
        code=mode or {15:"node",16:"field",17:"kv"}[stage]
        if stage==17 and code not in self.sheet.MODES:
            raise ValueError("Invalid ablation")
        name=f"s{stage}_{code}_{self.seed}.pt"
        if name not in self.modules:
            if stage==15:
                net=self.point.LocalTransformer(self.m)
            elif stage==16:
                net=self.decoder.InternalTransformer(self.m)
            elif stage==17:
                net=self.sheet.EdgeEvidence(code)
            else:
                raise ValueError("Unknown network")
            net.load_state_dict(torch.load(HOME/"weights"/name,map_location="cpu",weights_only=True),strict=True)
            self.modules[name]=net.to(self.device).eval().requires_grad_(False)
        return self.modules[name]

    def hidden_state(self,source):
        b=len(source["x"])
        if set(source)!={"x","v","shell","materials","mass"} or not 1<=b<=64:
            raise ValueError("Expected only the measured initial state and known exterior")
        fields=dict(x=(b,186,3),v=(b,186,3),shell=(b,186),mass=(b,186),materials=(b,2,2))
        for k,shape in fields.items():
            z=np.asarray(source[k])
            if z.shape!=shape or z.dtype.kind not in "fiu" or not np.isfinite(z).all():
                raise ValueError("Bad shape or type for "+k)
        if source["shell"].dtype.kind not in "iu" or not np.isin(source["shell"],[-1,0,1]).all():
            raise ValueError("Mask the 36 core labels with -1")
        if source["materials"].min()<0 or source["materials"].max()>1:
            raise ValueError("Invalid material range")
        d={k:self.tensor(v,torch.long if k=="shell" else torch.float32) for k,v in source.items()}
        self.geometry.check(d)
        return d

    def packet(self,step,rgb,z,b,probe=False):
        shape=(b,3,3,192,192) if probe else (b,3,192,192)
        if rgb.shape!=(*shape,3) or z.shape!=shape or rgb.dtype!=np.uint8 or z.dtype.kind not in "iu":
            raise ValueError("Expected registered 192x192 color and range planes")
        if z.min()<0 or z.max()>65535:
            raise ValueError("Depth must be integer 0..65535, with 0 meaning unavailable")
        return self.parent.raster.ImageSet(step,self.tensor(rgb.reshape(-1,3,192,192,3),torch.uint8),
                                          self.tensor(z.reshape(-1,3,192,192),torch.int32))

    @torch.no_grad()
    def assay(self,source):
        return Assay(self,source)

    @torch.no_grad()
    def infer(self,source,folder):
        session=self.assay(source)
        for t in PULSES:
            session.frame(t,*image(folder,t))
        return session.finish()

    @torch.no_grad()
    def stream(self,source,mode="local",estimate=None):
        return Forecast(self,source,mode,estimate)

    @torch.no_grad()
    def roll(self,source,folder,mode="local",estimate=None):
        view=self.stream(source,mode,estimate)
        if folder is not None:
            for step in DATES:
                view.frame(step,*image(folder,step))
        return view.finish()

    @torch.no_grad()
    def bonds(self,prefix,sequence,mode="kv",links=True):
        if mode not in ("HR","LATCH","dense","force","coarse",*self.sheet.MODES):
            raise ValueError("Unsupported bond method")
        if tuple(a["frame"] for a in sequence)!=(36,40,44,48):
            raise ValueError("Expected four ordered sheet observations")
        p,view=self.parent._sheet(prefix)
        packets=[]
        for sample in sequence:
            if set(sample)!={"seen","xy","known","broken","frame"}:
                raise ValueError("Unexpected sensor fields")
            seen=sample["seen"]
            if any(sample[k].dtype!=np.bool_ for k in ("known","seen","broken")):
                raise ValueError("Boolean masks required")
            xy=np.where(seen[...,None],sample["xy"],0.)
            z=[self.tensor(sample[k] if links else np.zeros_like(sample[k]),torch.bool) for k in ("known","broken")]
            packets.append(p.sensor.Packet(sample["frame"],self.tensor(seen,torch.bool),self.tensor(xy),*z))
        if mode in ("dense","force"):
            net=self.parent.network(11)
        elif mode in ("HR","LATCH"):
            net=None
        else:
            net=self.model(17,"kv" if mode=="coarse" else mode)
        policy=self.code["coarse" if mode=="coarse" else "17"]
        y=self.sheet.run17(p.mesh,p.core,(p.obs,"RISK",p.config),view,packets,"kv" if mode=="coarse" else mode,net,policy)
        keys=("x","v","first","cause","cum","work","residual","violations","post_force","post_loss","budget")
        result={k:arr(y[k]) for k in keys if k in y}
        result.update(seed=np.array(self.seed),mode=np.array(mode),links=np.array(links),
                      work_labels=np.array(self.parent.old.confidence.WORK))
        return result


class Assay:
    def __init__(self,api,source):
        self.api=api
        self.public=api.hidden_state(source)
        self.reader=api.pulse.Reader(api.geometry,api.rig,self.public,api.parent.network(10))
        self.n=len(source["x"])
        self.closed=False

    @torch.no_grad()
    def frame(self,step,rgb,depth):
        if self.closed:
            raise ValueError("Assay is closed")
        self.reader.frame(self.api.packet(step,rgb,depth,self.n,True))

    @torch.no_grad()
    def finish(self):
        if self.closed:
            raise ValueError("Assay is closed")
        api=self.api
        signals=self.reader.finish()
        policy=api.decoder.decode(api.model(16),signals,api.prior,api.code["16"])
        self.closed=True
        g=api.geometry
        return dict(**{k:arr(v) for k,v in policy.items()},core=arr(g.core),edges=arr(g.edges),
                    a=arr(g.a),b=arr(g.b),coverage=arr((signals[...,3]>0).float().mean((1,2,3))),
                    seed=np.array(api.seed),schema=np.array("field16"))


class Forecast:
    def __init__(self,api,source,mode,estimate):
        if mode not in api.point.ARMS:
            raise ValueError("Unsupported local observer")
        self.api=api
        self.closed=False
        self.n=len(source["x"])
        if estimate is None:
            prior=api.parent.state(source,False)
            world=api.parent.volume.Chamber(api.m,prior,api.parent.network(10))
            material=prior["category"].float()
        else:
            prior=api.hidden_state(source)
            g=api.geometry
            if not np.array_equal(estimate["core"],arr(g.core)) or not np.array_equal(estimate["edges"],arr(g.edges)):
                raise ValueError("The inferred material state uses another mesh")
            val=estimate["material"]
            mask=estimate["absent"]
            if mask.dtype!=np.bool_:
                raise ValueError("A hard initial connectivity hypothesis is required")
            field=api.tensor(val)
            world=g.chamber(prior,api.parent.network(10),field,api.tensor(mask,torch.bool))
            material=prior["shell"].float()
            material[:,g.core]=field
        net=api.model(15)
        if mode=="point":
            net=lambda z,a,l:api.model(15)(z,a,torch.zeros_like(l))
        gain=api.code["15"].get(mode,api.code["15"]["local"])
        self.pipe=api.point.PerNode(api.rig,world,prior,api.motion,net,material,mode,gain)
        self.material=material
        self.mode=mode

    @torch.no_grad()
    def frame(self,step,rgb,depth):
        if self.closed or len(self.pipe.changes)>=len(DATES) or step!=DATES[len(self.pipe.changes)]:
            raise ValueError("Only the next ordered camera arrival is allowed")
        self.pipe.frame(self.api.packet(step,rgb,depth,self.n))
        w=self.pipe.w
        return dict(x=arr(w.x),v=arr(w.v),first=arr(w.first),local=arr(self.pipe.changes[-1][1]))

    @torch.no_grad()
    def finish(self):
        if self.closed:
            raise ValueError("Forecast is closed")
        self.closed=True
        api=self.api
        y=self.pipe.finish()
        result={k:arr(v) for k,v in y.items() if torch.is_tensor(v)}
        result.update(mode=np.array(self.mode),dates=np.asarray(y.get("dates",[]),dtype=np.int64),
                      seed=np.array(api.seed),axis_a=arr(api.m.a),axis_b=arr(api.m.b),mixture=arr(self.material))
        return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--stage",choices=("ft15","estimate","impact","joint","ft17"),default="ft15")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--mode")
    p.add_argument("--input",type=Path)
    p.add_argument("--images",type=Path)
    p.add_argument("--estimate",type=Path)
    p.add_argument("--twin",choices=("A","B"),default="A")
    p.add_argument("--positions-only",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.check:
        index=verify()
        print("PASS",len(index["files"]),"kit entries",index["lock"])
        return
    dest=a.output or Path(a.stage+"_output.npz")
    if dest.exists():
        raise FileExistsError(dest)
    source=HOME/"sample"
    api=FieldLab(a.seed,a.device)
    if a.stage=="ft17":
        initial,seq=api.parent.old.stream.read_stream(a.input or HOME/"base/prior/sample/observed.npz")
        result=api.bonds(initial,seq,a.mode or "kv",not a.positions_only)
    elif a.stage=="ft15":
        result=api.roll(load(a.input or source/"moving.npz"),a.images or source/"tracking",a.mode or "local")
    elif a.stage=="estimate":
        result=api.infer(load(a.input or source/"public.npz"),a.images or source/f"survey{a.twin}")
    else:
        if a.estimate is None:
            p.error("--estimate must point to a saved inference from the probe stage")
        folder=(a.images or source/f"impact{a.twin}") if a.stage=="joint" else None
        result=api.roll(load(a.input or source/"public.npz"),folder,a.mode or "local",load(a.estimate))
    output(dest,result)
    if "violations" in result:
        print(dest,"shape",result["x"].shape,"constraint flags",result["violations"].tolist())
    else:
        print(dest,"node fractions",result["material"].shape,"estimated missing",result["absent"].sum(1).tolist())


if __name__=="__main__":
    main()
