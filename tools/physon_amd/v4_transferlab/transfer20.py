"""Offline inference on calibrated particle volumes and sheets, without simulator labels."""
import sys
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
import copy

HOME=Path(__file__).resolve().parent
LOCK="61cd96812e07ff77bb7abdf729083ee6d5e35325c57161eef88970f5611c84f5"
DATES=(8,20,32,44,56,68,80,96)
PULSE=(20,44,68,96)
ACTIONS=("strike","side","twist","cycle","notch")


def check():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    meta=json.loads((HOME/"release.json").read_text(encoding="utf8"))
    if meta["lock"]!=LOCK or meta["schema"]!="physon-transfer20":
        raise ValueError("Unknown release")
    for name,h in meta["files"].items():
        f=(HOME/name).resolve()
        if not f.is_relative_to(HOME) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError("Package verification failed on "+name)
    return meta


def arrays(path):
    with np.load(Path(path),allow_pickle=False) as src:
        return {k:src[k] for k in src.files}


def save(path,data):
    with Path(path).open("xb") as fp:
        np.savez_compressed(fp,**data)


def array(t):
    return t.detach().cpu().numpy().copy()


def read_packet(path,t):
    z=arrays(Path(path)/f"camera_{t:03d}.npz")
    return z["rgb"],z["depth"]


def checksum(fields):
    h=hashlib.sha256()
    for k,v in sorted(fields.items()):
        if k=="digest":
            continue
        z=np.ascontiguousarray(v)
        h.update((k+str(z.dtype)+str(z.shape)).encode("ascii"))
        h.update(z.tobytes())
    return h.hexdigest()


class Transfer:
    def __init__(self,seed=101,device="cpu",fast=False):
        self.meta=check()
        if seed not in self.meta["seeds"]:
            raise ValueError("Expected model seed 101..108")
        sys.path.insert(0,str(HOME/"earlier"))
        import confirm17
        if not Path(confirm17.__file__).resolve().is_relative_to(HOME/"earlier"):
            raise RuntimeError("Load in a clean Python interpreter")
        self.seed=seed
        self.policy=self.meta["policy"]
        self.parent=confirm17.Confirmation(seed,device,fast)
        self.device=self.parent.device
        self.tensor=self.parent.tensor
        sys.path.insert(0,str(HOME/"models"))
        import grid19,monitor18,interior19,shield20,policy20,mechanics20,consistency20,reconcile20,actions19
        self.mgmt=grid19
        self.watch=monitor18
        self.reader=interior19
        self.plate=policy20
        self.mechanics=mechanics20
        self.aux=consistency20
        self.risk=reconcile20
        self.actions=actions19
        self.types=dict(A=monitor18.Reliability,B=interior19.Field,P=shield20.Calibrated,V=mechanics20.Hazard,
                        E=consistency20.Evidence)
        self.modules={}
        self.domains={}
        for kind in self.types.values():
            if not Path(sys.modules[kind.__module__].__file__).resolve().is_relative_to(HOME/"models"):
                raise RuntimeError("Do not mix research modules and portable modules")

    def model(self,k):
        if k not in self.modules:
            path=HOME/"weights"/f"transfer{k}_{self.seed}.pt"
            model=self.types[k]()
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
            self.modules[k]=model.to(self.device).eval().requires_grad_(False)
        return self.modules[k]

    def domain(self,shape):
        shape=tuple(int(t) for t in shape)
        if shape not in self.domains:
            m=self.mgmt.Brick(shape,False,self.device)
            self.domains[shape]=(m,self.mgmt.ArrayRig(m),self.mgmt.Brick(shape,True,self.device))
        return self.domains[shape]

    def public(self,m,p):
        if set(p)!={"x","v","shell","materials","mass"} or not 1<=len(p["x"])<=64:
            raise ValueError("Provide only the public resting specimen and input velocity")
        if np.asarray(p["shell"]).dtype.kind not in "iu" or not np.isin(p["shell"],[-1,0,1]).all():
            raise ValueError("Expected known outer classes and unknown interior")
        if not np.isfinite(p["materials"]).all() or p["materials"].min()<0. or p["materials"].max()>1.:
            raise ValueError("Material table out of range")
        p={k:self.tensor(np.ascontiguousarray(v).copy(),torch.long if k=="shell" else torch.float32) for k,v in p.items()}
        m.validate(p)
        q=m.axes(p)
        if not torch.allclose(q@q.transpose(1,2),torch.eye(3,device=self.device)[None],atol=.0001,rtol=.0001):
            raise ValueError("The given initial coordinates do not use this lattice")
        return p

    @torch.no_grad()
    def track(self,public,prior,mode="online"):
        """Streaming times are fixed, shock times are unknown. There is no reference argument."""
        if mode not in ("online","instant","threshold","always","change"):
            raise ValueError("Unsupported update rule")
        return Stream(self,public,prior,mode)

    @torch.no_grad()
    def motion(self,public,survey,folder,mode="online"):
        prev=self.parent.infer(public,survey)
        if mode in ("fixed","off"):
            return self.parent.roll(public,folder if mode=="fixed" else None,"trust" if mode=="fixed" else "local",prev)
        stream=self.track(public,prev,mode)
        for t in DATES:
            stream.frame(t,*read_packet(folder,t))
        return stream.finish()

    @torch.no_grad()
    def infer(self,public,shape,packets):
        m,rig,_=self.domain(shape)
        p=self.public(m,public)
        base=self.parent.parent.network(10)
        if isinstance(packets,(str,Path)):
            packets=[(t,*read_packet(packets,t)) for t in PULSE]
        if tuple(t for t,rgb,z in packets)!=PULSE:
            raise ValueError("Expect four ordered exposures, each with three reset load trials")
        images=[self.parent.packet(t,rgb,z,len(p["x"]),True) for t,rgb,z in packets]
        x=self.mgmt.observe(m,rig,p,base,images)
        estimate=self.reader.estimate(m,self.model("B"),x,p,self.policy["prior"],self.policy["decode"])
        extra=self.aux.supplemental(m,p,base,x,estimate,self.model("E"))
        state=dict(seed=np.array(self.seed),shape=np.array(m.shape),ids=array(m.core_id),a=array(m.u),b=array(m.w),
                   step=np.array(0),evidence_through=np.array(PULSE[-1]),uncertain=array(extra),
                   coverage=array(x[...,3].gt(0.).float().mean((1,2,3))))
        state.update({k:array(v) for k,v in p.items()})
        state.update({k:array(v) for k,v in estimate.items()})
        state["digest"]=np.array(checksum(state))
        return state

    @torch.no_grad()
    def fork(self,state,action,protect=True,keep_forces=False):
        if action not in ACTIONS or int(state["seed"])!=self.seed or int(state["step"])!=0:
            raise ValueError("Wrong branch action, model seed or initial time")
        if str(state["digest"])!=checksum(state):
            raise ValueError("A frozen estimate was modified")
        m,_,cut=self.domain(state["shape"])
        if not all(np.array_equal(state[k],array(v)) for k,v in (("ids",m.core_id),("a",m.u),("b",m.w))):
            raise ValueError("Wrong hidden point identities or connectivity")
        p=self.public(m,{k:state[k] for k in ("x","v","mass","shell","materials")})
        if state["absent"].dtype!=np.bool_ or not np.array_equal(state["absent"],state["prob"]>=self.policy["decode"][1]):
            raise ValueError("Invalid initial commits")
        est={k:self.tensor(state[k].copy(),torch.bool if k=="absent" else torch.float32)
             for k in ("material","sd","prob","absent","uncertain")}
        g,q,z=self.actions.mount(m,cut,p,est,action)
        net=self.parent.parent.network(10)
        if protect:
            mode,parameters=self.policy["volume"]
            if mode!="residual":
                raise ValueError("Unknown support allocation version")
            y=self.risk.reconcile(g,q,z,net,action,self.model("V"),parameters)
        else:
            y=self.mechanics.run_volume(g,q,z,net,action)
        out={k:array(v) for k,v in y.items() if torch.is_tensor(v) and (keep_forces or k not in ("pair","loss"))}
        out.update(geometry=array(g.ref),axis_a=array(g.a),axis_b=array(g.b),body=np.array(g.bound),source=array(g.keep),
                   action=np.array(action),protected=np.array(protect),seed=np.array(self.seed),parent_digest=state["digest"].copy())
        return out

    @torch.no_grad()
    def sheet(self,prefix,sequence,links=False,mode="guarded"):
        if mode in ("recheck","LATCH"):
            return self.parent.bonds(prefix,sequence,mode,links)
        if mode!="guarded":
            raise ValueError("Unknown sheet policy")
        if tuple(a["frame"] for a in sequence)!=(36,40,44,48):
            raise ValueError("Expected four ordered sheet observations")
        p,view=self.parent.parent._sheet(prefix)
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
        models={"calibrated":self.model("P"),"kv":self.parent.model(17)}
        y=self.plate.run_sheet(p.mesh,p.core,(p.obs,"RISK",p.config),view,packets,models,self.policy["plane"])
        keys=("x","v","first","cause","cum","work","residual","violations","post_force","post_loss","allowance")
        return {k:array(y[k]) for k in keys}


class Stream:
    def __init__(self,api,public,state,mode):
        self.api=api
        old=api.parent
        m=old.geometry
        if not np.array_equal(array(m.core),state["core"]) or not np.array_equal(array(m.edges),state["edges"]):
            raise ValueError("Use an estimate of this specimen")
        p=old.hidden_state(public)
        if state["absent"].dtype!=np.bool_:
            raise ValueError("Expected initial binary connectivity")
        est=dict(material=api.tensor(state["material"].copy()),absent=api.tensor(state["absent"].copy(),torch.bool))
        self.w=api.watch.Online(m,old.rig,old.parent.network(10),p,est,old.model(15),api.model("A"),api.policy["alarm"],
                                 "learned" if mode=="online" else mode)
        self.n=len(p["x"])

    @torch.no_grad()
    def frame(self,t,rgb,z):
        if self.w.done:
            raise ValueError("Stream is closed")
        self.w.frame(self.api.parent.packet(t,rgb,z,self.n))
        state=self.w.w
        return dict(x=array(state.x),v=array(state.v),first=array(state.first),
                    monitor=array(self.w.audit[-1]),local=array(self.w.changes[-1][1]))

    @torch.no_grad()
    def finish(self):
        y=self.w.finish()
        m=self.w.m
        result={k:array(v) for k,v in y.items() if torch.is_tensor(v)}
        result.update(axis_a=array(m.a),axis_b=array(m.b),mixture=array(self.w.material),
                      seed=np.array(self.api.seed),dates=np.asarray(y.get("dates",[])))
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--task",choices=(*ACTIONS,"kick","still","X","XB","infer"),default="kick")
    p.add_argument("--sample",choices=("normal","long"),default="long")
    p.add_argument("--state",type=Path)
    p.add_argument("--plain",action="store_true")
    p.add_argument("--forces",action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.check:
        h=check()
        print("PASS",len(h["files"]),"registered files",h["lock"])
        return
    if not a.out or a.out.exists():
        p.error("Specify --out with a new file name")
    torch.set_num_threads(3)
    api=Transfer(a.seed,a.device)
    folder=HOME/"sample20"
    if a.task in ("kick","still"):
        f=folder/"motion"
        data=api.motion(arrays(f/"public.npz"),f/"survey",f/a.task,"off" if a.plain else "online")
        if "monitor" in data:
            print("Probability at each date",data["monitor"][...,1])
    elif a.task in ("X","XB"):
        prefix,seq=api.parent.parent.old.stream.read_stream(HOME/"earlier/base/prior/sample/observed.npz")
        data=api.sheet(prefix,seq,a.task=="XB","LATCH" if a.plain else "guarded")
    else:
        if a.state:
            state=arrays(a.state)
        else:
            f=folder/a.sample
            shape=(6,5,5) if a.sample=="normal" else (8,5,5)
            state=api.infer(arrays(f/"public.npz"),shape,f/"survey")
        print("Source state",state["digest"])
        data=state if a.task=="infer" else api.fork(state,a.task,not a.plain,a.forces)
    if "violations" in data and data["violations"].any():
        raise RuntimeError("Physics contract violation")
    save(a.out,data)
    print("SAVED",a.out,data["x"].shape)


if __name__=="__main__":
    main()
