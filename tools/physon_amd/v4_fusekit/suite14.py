"""Self-contained FT11-14 physical forecasts. The only camera API accepts calibrated pixels."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import numpy as np
import torch

HOME=Path(__file__).resolve().parent
DATES=(8,20,32,44,56,68,80,96)
TWO=(32,36,40,44,48)
SEAL="e19295862d82ff3edf1fa86cbd97c5e421fc46c469d9ec3bd3b44122156e62ba"


def verify():
    if not __debug__:
        raise RuntimeError("Use a Python interpreter with assertions enabled")
    spec=json.loads((HOME/"manifest.json").read_text(encoding="utf8"))
    if spec["lock"]!=SEAL or spec["schema"]!="physon-v04-fusion":
        raise ValueError("Unknown release")
    for name,h in spec["files"].items():
        f=(HOME/name).resolve()
        if not f.is_relative_to(HOME) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError("Release integrity error in "+name)
    return spec


def load_npz(f):
    with np.load(f,allow_pickle=False) as z:
        return {name:z[name] for name in z.files}


def pixels(path,step):
    """Read only one exposure. Missing cameras are represented by blank planes, never by future images."""
    from PIL import Image
    images=[]
    depth=[]
    for camera in range(3):
        root=Path(path)/f"cam{camera}"
        rgb=root/f"rgb_{step:03d}.png"
        z=root/f"depth_{step:03d}.png"
        if not rgb.exists() and not z.exists():
            images.append(np.zeros((192,192,3),np.uint8))
            depth.append(np.zeros((192,192),np.int32))
            continue
        with Image.open(rgb) as im:
            if im.size!=(192,192) or im.mode!="RGB":
                raise ValueError("RGB pixels must be 192 x 192 x 3")
            images.append(np.asarray(im).copy())
        with Image.open(z) as im:
            plane=np.asarray(im)
            if plane.shape!=(192,192) or plane.dtype.kind not in "iu" or plane.dtype.itemsize<2:
                raise ValueError("A registered 16-bit range plane is required")
            depth.append(plane.astype(np.int32))
    return np.stack(images)[None],np.stack(depth)[None]


def array(t):
    return t.detach().cpu().numpy().copy()


class Gain:
    def __init__(self,model,beta):
        self.model=model
        self.beta=beta

    def __call__(self,x):
        z,w=self.model(x)
        return torch.cat((z[...,:3],z[...,3:]*self.beta),-1),w


class Fusion:
    """One set of loaded weights, any number of independent causal streams."""
    def __init__(self,seed=101,device="cpu",fast=False):
        self.index=verify()
        self.settings=self.index["settings"]
        if seed not in range(101,109):
            raise ValueError("Archived seeds are 101 to 108")
        self.seed=int(seed)
        sys.path[:0]=[str(HOME/"prior"),str(HOME/"model")]
        import revised
        self.old=revised.RevisedSuite(self.seed,device,fast,root=HOME/"prior")
        self.device=self.old.device
        import observer13,belief14,volume13,rig13,restore12,memory11,select11
        for module in (revised,observer13,belief14,volume13,rig13,restore12,memory11,select11):
            if not Path(module.__file__).resolve().is_relative_to(HOME):
                raise RuntimeError("Use a fresh interpreter without previously loaded research modules")
        self.recognizer=belief14
        self.motion=observer13
        self.raster=rig13
        self.volume=volume13
        self.sensors=restore12
        self.memory=memory11
        self.selective=select11
        self.mesh=volume13.Mesh3(device)
        self.rig=rig13.Rig(self.mesh)
        self.loaded={}

    def network(self,stage,mode="main"):
        k=(stage,mode)
        if k not in self.loaded:
            if stage==10:
                obj=self.old.learned(self.old.model3.VolumeTransformer(),f"volume_{self.seed}.pt")
            else:
                name=HOME/"weights"/f"f{stage}_{mode}_{self.seed}.pt"
                obj={11:self.memory.MaterialTime,12:self.sensors.RobustVision,
                     13:self.motion.MultiView,14:self.recognizer.Evidence}[stage]()
                obj.load_state_dict(torch.load(name,map_location="cpu",weights_only=True),strict=True)
            self.loaded[k]=obj.eval().requires_grad_(False).to(self.device)
        return self.loaded[k]

    def state(self,initial,hidden):
        n=186
        b=len(initial["x"])
        if b<1 or b>(64 if not hidden else 16):
            raise ValueError("Supply 1..64 bodies or 1..16 banks of four hypotheses")
        fields=dict(x=(b,n,3),v=(b,n,3),mass=(b,n),materials=(b,2,2))
        if hidden:
            fields.update(shell=(b,n))
        else:
            fields.update(category=(b,n),absent=(b,1504))
        if set(initial)!=set(fields):
            raise ValueError("Unexpected input, only the specified public fields are accepted")
        d={}
        for k,shape in fields.items():
            a=np.asarray(initial[k])
            if a.shape!=shape or a.dtype.kind not in "fiub" or not np.isfinite(a).all():
                raise ValueError("Invalid "+k)
            if k in ("category","shell") and (a.dtype.kind not in "iu" or not np.isin(a,(-1,0,1)).all()):
                raise ValueError("Material descriptors must be integers")
            if k=="absent" and a.dtype!=np.bool_:
                raise ValueError("Use a boolean initial cut mask")
            dtype=torch.long if k in ("category","shell") else torch.bool if k=="absent" else torch.float32
            d[k]=self.old.tensor(a,dtype)
        if (d["materials"]<0).any() or (d["materials"]>1).any() or (d["mass"]<=0).any():
            raise ValueError("Outside the calibrated family")
        if hidden:
            mask=self.volume.masks(self.mesh)[0]
            if not (d["mass"]==1.18).all() or not (d["shell"][:,mask]==-1).all() or (d["shell"][:,~mask]<0).any():
                raise ValueError("Use constant mass and withhold the 36 inner labels")
            return self.volume.hypotheses(self.mesh,d)
        return d

    @torch.no_grad()
    def stream(self,initial,mode="multi",hidden=False):
        return ObserverStream(self,initial,mode,hidden)

    @torch.no_grad()
    def run3(self,initial,folder,mode="multi",hidden=False):
        session=self.stream(initial,mode,hidden)
        if mode!="open":
            for step in DATES:
                if mode=="early" and step>32:
                    break
                session.frame(step,*pixels(folder,step))
        return session.finish()

    @torch.no_grad()
    def _sheet(self,prefix):
        self.old.start(prefix,"HR")
        p=self.old.core
        d={k:self.old.tensor(v,torch.int16 if k=="first" else torch.float32) for k,v in prefix.items()}
        d["axis"]=torch.einsum("nj,bkj->bnk",p.mesh.ref,d["A"])
        return p,p.sensor.prior_view(d)

    @torch.no_grad()
    def bonds(self,prefix,packets,policy="LATCH"):
        if policy in ("LATCH","HR"):
            return self.old.observe(prefix,packets,policy)
        if policy not in ("rule","current","dense","selective"):
            raise ValueError("Unknown material strategy")
        if tuple(p["frame"] for p in packets)!=TWO[1:]:
            raise ValueError("Expected 36,40,44,48 in order")
        p,view=self._sheet(prefix)
        args=(p.mesh,p.core,(p.obs,"RISK",p.config),view,self.network(11))
        if policy=="selective":
            w=self.selective.Selective(*args,self.settings["selective"])
        else:
            w=self.memory.Autonomous(*args,self.settings["memory"],rule=policy=="rule",static=policy=="current")
        p.world=w
        for packet in packets:
            p.advance(packet["frame"])
            p.observe(**packet)
        p.advance(64)
        out=p.result()
        out.update(mode=np.array(policy),work=array(w.output()["work"]),dynamic=array(torch.stack(w.updates,1)),
                   update_frames=np.array(self.memory.CLOCK),work_labels=np.array(self.old.confidence.WORK))
        return out

    @torch.no_grad()
    def track2(self,prefix,rgb,depth,mode="VD",method="gate"):
        if mode not in ("V","VD") or method not in ("old","gauss","net","gate"):
            raise ValueError("Expected V or VD and a supported sensor")
        if method=="old":
            return self.old.track(prefix,rgb,depth,mode,"HR")
        p,view=self._sheet(prefix)
        if rgb.shape!=(p.b,5,512,512,3) or rgb.dtype!=np.uint8 or depth.shape!=(p.b,5,512,512):
            raise ValueError("Expected a calibrated 5-frame sheet input")
        if depth.dtype.kind not in "iu" or depth.min()<0 or depth.max()>65535:
            raise ValueError("Invalid depth")
        p.world=self.old.engine.World(p.mesh,p.core,p.obs,*view,"RISK",p.config)
        tracker=self.network(12,mode)
        readings=[]
        for j,t in enumerate(TWO):
            frame=self.old.camera.CameraFrame(t,self.old.tensor(rgb[:,j],torch.uint8),self.old.tensor(depth[:,j],torch.int32))
            if j==0:
                sensor=self.sensors.Stream12(p.world.x,frame,tracker,mode,method,self.settings[mode])
                continue
            p.advance(t)
            q=sensor.packet(p.mesh,p.world.x,frame)
            p.world.observe(q)
            readings.append(q)
        p.advance(64)
        y=p.result()
        y.update(seen=array(torch.stack([a.seen for a in readings],1)),
                 tracked=array(torch.stack([a.xy for a in readings],1)),
                 confidence=array(torch.stack(sensor.conf,1)),mode=np.array(mode),method=np.array(method))
        return y

class ObserverStream:
    """One immutable initial prior, independent hypothesis states, and an explicit measurement clock."""
    def __init__(self,model,initial,mode,hidden):
        if mode not in ("multi","single","second","third","early","rgb","open","fixed","memoryless","log","known"):
            raise ValueError("Unsupported observation mode")
        if (hidden and mode not in ("multi","known")) or (not hidden and mode=="known"):
            raise ValueError("Hidden banks support known or multi")
        self.hidden=hidden
        self.model=model
        self.mode=mode
        self.device=model.mesh.ref.device
        self.b=len(initial["x"])
        self.valid=True
        self.index=0
        state=model.state(initial,hidden)
        sensor=Gain(model.network(13),model.settings["velocity"])
        self.sim=model.motion.Stream3(model.rig,model.network(10),sensor,state,"open" if mode=="known" else mode,
                                       4 if hidden else 1,*model.settings["fixed"])
        self.scores=[]
        self.evidence=[]
        self.online=[]

    @torch.no_grad()
    def frame(self,step,rgb,depth):
        if not self.valid or self.mode=="open" or self.index>=len(DATES) or DATES[self.index]!=step:
            raise ValueError("Use each exposure once, in causal order")
        if self.mode=="early" and step>32:
            raise ValueError("Early stream stops at 32")
        if rgb.shape!=(self.b,3,192,192,3) or rgb.dtype!=np.uint8 or depth.shape!=(self.b,3,192,192):
            raise ValueError("Expected three RGB and three registered depth planes")
        if depth.dtype.kind not in "iu" or depth.min()<0 or depth.max()>65535:
            raise ValueError("Expected integer depth from 0 to 65535")
        f=self.model.raster.ImageSet(step,self.model.old.tensor(rgb,torch.uint8),
                                     self.model.old.tensor(depth,torch.int32))
        w=self.sim.world
        if self.mode=="known":
            w.advance(step)
        else:
            self.sim.frame(f)
        self.index+=1
        row=dict(step=step)
        if self.hidden:
            evidence=self.model.recognizer
            obs=evidence.cost_frame(self.model.rig,f,w.x,False)
            probe=(w.hit.view(self.b,4).amin(1)<=step)&f.rgb.amax((1,2,3,4)).gt(44)
            self.evidence.append(torch.where(probe[:,None,None,None],obs,torch.zeros_like(obs)))
            history=torch.stack(self.evidence,1)
            logits=self.model.network(14)(history)[:,-1]/self.model.settings["learned"]
            posterior=logits.softmax(-1)
            option=posterior.argmax(-1)
            self.scores.append(posterior)
            index=torch.arange(self.b,device=self.device)*4+option
            row.update(probabilities=array(posterior),hypothesis=array(option))
        else:
            index=torch.arange(self.b,device=self.device)
        self.online.append(w.x[index])
        row.update(x=array(w.x[index]),v=array(w.v[index]),first=array(w.first[index]))
        return row

    @torch.no_grad()
    def finish(self):
        if not self.valid or (self.hidden and not self.scores):
            raise ValueError("No active stream or no observations")
        self.valid=False
        y=self.sim.finish()
        result=dict(seed=np.array(self.model.seed),mode=np.array(self.mode),dt=np.array(.01),
                    received=np.asarray(DATES[:self.index],dtype=np.int64),
                    axis_a=array(self.model.mesh.a),axis_b=array(self.model.mesh.b),
                    violations=array(y["violations"]),residual=array(y["residual"]))
        if self.online:
            result["online_x"]=array(torch.stack(self.online,1))
        if self.hidden:
            probs=torch.stack(self.scores,1)
            option=probs[:,-1].argmax(-1)
            index=4*torch.arange(self.b,device=self.device)+option
            result.update(probabilities=array(probs),hypothesis=array(option),
                          material_probability=array(probs[:,:,2:].sum(-1)),
                          missing_probability=array(probs[:,:,(1,3)].sum(-1)),
                          branch_x=array(y["x"].unflatten(0,(self.b,4))),
                          branch_first=array(y["first"].unflatten(0,(self.b,4))))
        else:
            index=torch.arange(self.b,device=self.device)
        for name in ("x","v","first","hit","impulse","energy","overlap","contact","correction","work",
                     "jumps","pre","seen","mix","delta"):
            if name in y:
                result[name]=array(y[name][index])
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--stage",choices=("ft11","ft12","ft13","ft14"),default="ft13")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--mode")
    p.add_argument("--method",choices=("old","gauss","net","gate"),default="gate")
    p.add_argument("--input",type=Path)
    p.add_argument("--images",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.check:
        table=verify()
        print("PASS",len(table["files"]),"manifest entries",table["lock"])
        return
    dest=a.output or Path(a.stage+"_output.npz")
    if dest.exists():
        raise FileExistsError(dest)
    kit=Fusion(a.seed,a.device)
    inputs=HOME/"samples"
    prior=HOME/"prior/sample"
    if a.stage=="ft11":
        data,seq=kit.old.stream.read_stream(a.input or prior/"observed.npz")
        result=kit.bonds(data,seq,a.mode or "LATCH")
    elif a.stage=="ft12":
        from suite import load_camera
        mode=a.mode or "VD"
        rgb,depth=load_camera(a.images or inputs/"jpeg65",mode)
        result=kit.track2(load_npz(a.input or prior/"start.npz"),rgb,depth,mode,a.method)
    else:
        hidden=a.stage=="ft14"
        init=load_npz(a.input or inputs/(a.stage+".npz"))
        result=kit.run3(init,a.images or inputs/a.stage,a.mode or "multi",hidden)
    with dest.open("xb") as stream:
        np.savez_compressed(stream,**result)
    print(dest,a.stage,result["x"].shape,"constraint flags",result["violations"].tolist())
    if "probabilities" in result:
        print("Final hypothesis probabilities",result["probabilities"][:,-1])


if __name__=="__main__":
    main()
