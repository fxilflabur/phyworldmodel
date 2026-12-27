"""Optional frozen retest policies for the FT11-14 kit. Version 1 predictions remain unchanged."""
import sys
import argparse
from pathlib import Path
import hashlib
import json
import torch
import numpy as np
from suite14 import Fusion,ObserverStream,load_npz,pixels,DATES,HOME,array,verify

SEAL="3913b222657972f190c6fccb3a6c0b9db589fadc6b17b9e336b0a03171e4c871"


def check():
    base=verify()
    spec=json.loads((HOME/"controls.json").read_text(encoding="utf8"))
    if spec["parent"]!=base["lock"] or spec["seal"]!=SEAL:
        raise ValueError("Wrong controls record")
    for name,value in spec["files"].items():
        path=(HOME/name).resolve()
        if not path.is_relative_to(HOME) or hashlib.sha256(path.read_bytes()).hexdigest()!=value:
            raise ValueError("Incorrect "+name)
    return spec["options"]


class Controlled(Fusion):
    def __init__(self,seed=101,device="cpu",fast=False):
        self.options=check()
        super().__init__(seed,device,fast)
        import adjust14
        if Path(adjust14.__file__).resolve().parent!=HOME/"model":
            raise RuntimeError("Unexpected module location")
        self.controls=adjust14

    @torch.no_grad()
    def stream(self,initial,mode="multi",hidden=False):
        if mode in ("contact","drop","drop_contact","blend","contact_blend"):
            return ControlledStream(self,initial,mode,hidden)
        return super().stream(initial,mode,hidden)

    @torch.no_grad()
    def bonds(self,prefix,packets,policy="LATCH"):
        if policy!="force":
            return super().bonds(prefix,packets,policy)
        if tuple(v["frame"] for v in packets)!=(36,40,44,48):
            raise ValueError("Use an ordered observation sequence")
        p,view=self._sheet(prefix)
        w=self.controls.LoadAware(p.mesh,p.core,(p.obs,"RISK",p.config),view,self.network(11),self.options["11"])
        p.world=w
        for v in packets:
            p.advance(v["frame"])
            p.observe(**v)
        p.advance(64)
        out=p.result()
        out.update(mode=np.array(policy),work=array(w.output()["work"]),dynamic=array(torch.stack(w.updates,1)),
                   update_frames=np.array(self.memory.CLOCK),work_labels=np.array(self.old.confidence.WORK))
        return out

    @torch.no_grad()
    def track2(self,prefix,rgb,depth,mode="VD",method="gate"):
        if method!="velocity":
            return super().track2(prefix,rgb,depth,mode,method)
        if mode!="V" or rgb.dtype!=np.uint8 or depth.dtype.kind not in "iu":
            raise ValueError("The velocity control applies only to RGB video")
        p,view=self._sheet(prefix)
        if rgb.shape!=(p.b,5,512,512,3) or depth.shape!=(p.b,5,512,512):
            raise ValueError("Wrong image shape")
        frames=[self.old.camera.CameraFrame(t,self.old.tensor(rgb[:,j],torch.uint8),self.old.tensor(depth[:,j],torch.int32))
                for j,t in enumerate((32,36,40,44,48))]
        y=self.controls.forecast12(p.mesh,p.core,(p.obs,"RISK",p.config),view,frames,self.network(12,mode),self.options["12"])
        out={k:array(y[k]) for k in ("x","v","first","cause","residual","violations","confidence")}
        out.update(mode=np.array(mode),method=np.array(method),risk=array(y["cum"]),seed=np.array(self.seed),
                   seen=array(torch.stack([a.seen for a in y["measurements"]],1)),
                   tracked=array(torch.stack([a.xy for a in y["measurements"]],1)))
        return out


class ControlledStream(ObserverStream):
    def __init__(self,model,initial,choice,hidden):
        if hidden!=(choice in ("blend","contact_blend")):
            raise ValueError("Select the correct sensor and state mode")
        super().__init__(model,initial,"multi",hidden)
        self.choice=choice
        if choice in ("contact","contact_blend","drop_contact"):
            self.sim.model=model.controls.Engagement(self.sim.model,model.options["13"])

    @torch.no_grad()
    def frame(self,step,rgb,depth):
        if self.choice.startswith("drop"):
            rgb,depth=rgb.copy(),depth.copy()
            rgb[:,self.index%3]=0
            depth[:,self.index%3]=0
        out=super().frame(step,rgb,depth)
        if self.hidden:
            records=torch.stack(self.evidence,1)
            logits=self.model.network(14)(records)/self.model.settings["learned"]
            explicit=self.model.recognizer.logits_from_cost(records)
            post=self.model.controls.pool(dict(learned=logits,explicit=explicit),self.model.options["14"])[:,-1]
            choice=post.argmax(-1)
            index=4*torch.arange(self.b,device=self.device)+choice
            self.scores[-1]=post
            self.online[-1]=self.sim.world.x[index]
            out.update(probabilities=array(post),hypothesis=array(choice),x=array(self.online[-1]),
                       v=array(self.sim.world.v[index]),first=array(self.sim.world.first[index]))
        return out

    def finish(self):
        result=super().finish()
        result["mode"]=np.array(self.choice)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--stage",choices=("ft11","ft12","ft13","ft14"),default="ft13")
    p.add_argument("--input",type=Path)
    p.add_argument("--images",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--mode")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.check:
        print("PASS prior and controls",check())
        return
    dest=args.output or Path(args.stage+"_control.npz")
    if dest.exists():
        raise FileExistsError(dest)
    suite=Controlled(args.seed,args.device)
    prior=HOME/"prior/sample"
    if args.stage=="ft11":
        prefix,seq=suite.old.stream.read_stream(args.input or prior/"observed.npz")
        result=suite.bonds(prefix,seq,args.mode or "force")
    elif args.stage=="ft12":
        from suite import load_camera
        rgb,z=load_camera(args.images or HOME/"samples/jpeg65","V")
        result=suite.track2(load_npz(args.input or prior/"start.npz"),rgb,z,"V",args.mode or "velocity")
    else:
        bank=args.stage=="ft14"
        prefix=load_npz(args.input or HOME/f"samples/{args.stage}.npz")
        key=args.mode or ("contact_blend" if bank else "contact")
        result=suite.run3(prefix,args.images or HOME/"samples"/args.stage,key,bank)
    with dest.open("xb") as stream:
        np.savez_compressed(stream,**result)
    print(dest,result["mode"],result["x"].shape,result["violations"].tolist())


if __name__=="__main__":
    main()
