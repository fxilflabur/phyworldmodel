"""Portable independent confirmations of FT18 and FT19, and paired FT20-P allocations."""
import argparse
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"first"))
from transfer20 import Transfer,Stream,read_packet,checksum,arrays,array,save,ACTIONS,DATES,PULSE

SEAL="f35a41bfe997121970f6c1913d7214c49906eaece11c0c72e018545cb14a9428"


def check():
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    z=json.loads((HERE/"recheck.json").read_text(encoding="utf8"))
    if z["schema"]!="physon-confirm20" or z["lock"]!=SEAL:
        raise ValueError("Wrong release")
    for k,h in z["files"].items():
        f=(HERE/k).resolve()
        if not f.is_relative_to(HERE) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError("Check failed "+k)
    return z


class FollowUp:
    def __init__(self,seed=101,device="cpu",fast=False):
        self.meta=check()
        self.primary=Transfer(seed,device,fast)
        self.policy=self.meta["policy"]
        self.device=self.primary.device
        self.seed=seed
        sys.path.insert(0,str(HERE/"extension"))
        import deadline18,refine19,safe20,matched20
        for module in (deadline18,refine19,safe20,matched20):
            if not Path(module.__file__).resolve().is_relative_to(HERE/"extension"):
                raise RuntimeError("Use an isolated process for the release")
        self.final=deadline18
        self.material=refine19
        self.simple=safe20
        self.synchronous=matched20
        self.modules={}

    def model(self,k):
        if k not in self.modules:
            pipe={"A":self.final.Terminal,"B":self.material.Correction}[k]()
            f=HERE/"weights"/f"final{k}_{self.seed}.pt"
            pipe.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
            self.modules[k]=pipe.eval().to(self.device).requires_grad_(False)
        return self.modules[k]

    @torch.no_grad()
    def track(self,public,prior):
        return FinalSession(self,public,prior)

    @torch.no_grad()
    def motion(self,public,survey,images):
        state=self.primary.parent.infer(public,survey)
        tracker=self.track(public,state)
        for t in DATES:
            tracker.frame(t,*read_packet(images,t))
        return tracker.finish()

    @torch.no_grad()
    def infer(self,public,shape,packets,variant="joint"):
        u=self.primary
        m,rig,_=u.domain(shape)
        p=u.public(m,public)
        if isinstance(packets,(str,Path)):
            packets=[(t,*read_packet(packets,t)) for t in PULSE]
        if tuple(q[0] for q in packets)!=PULSE or variant not in ("joint","material","links","original"):
            raise ValueError("Invalid optical sequence or hypothesis")
        images=[u.parent.packet(t,rgb,depth,len(p["x"]),True) for t,rgb,depth in packets]
        base=u.parent.parent.network(10)
        x=u.mgmt.observe(m,rig,p,base,images)
        old=u.reader.estimate(m,u.model("B"),x,p,self.policy["prior"],self.policy["decode"])
        old["uncertain"]=u.aux.supplemental(m,p,base,x,old,u.model("E"))
        result=self.material.correct(m,p,base,x,old,self.model("B"),self.policy["field"])
        state=self.material.options(m,p,old,result)[variant]
        z=dict(seed=np.array(self.seed),shape=np.asarray(m.shape),ids=array(m.core_id),a=array(m.u),b=array(m.w),
               step=np.array(0),evidence_through=np.array(PULSE[-1]),variant=np.array(variant),
               coverage=array((x[...,3]>0.).float().mean((1,2,3))))
        z.update({k:array(v) for k,v in p.items()})
        z.update({k:array(v) for k,v in state.items()})
        z["digest"]=np.array(checksum(z))
        return z

    @torch.no_grad()
    def fork(self,state,action):
        if str(state["digest"])!=checksum(state) or int(state["seed"])!=self.seed or int(state["step"])!=0:
            raise ValueError("Inconsistent frozen state")
        if action not in ACTIONS or str(state["variant"]) not in ("joint","material","links","original"):
            raise ValueError("Invalid control or initial hypothesis")
        api=self.primary
        m,_,cut=api.domain(state["shape"])
        if not all(np.array_equal(state[k],array(v)) for k,v in (("ids",m.core_id),("a",m.u),("b",m.w))):
            raise ValueError("Hidden identity changed")
        p=api.public(m,{k:state[k] for k in ("x","v","materials","mass","shell")})
        if state["absent"].dtype!=np.bool_:
            raise ValueError("Boolean commits required")
        z=dict(material=api.tensor(state["material"].copy()),absent=api.tensor(state["absent"].copy(),torch.bool))
        g,q,v=api.actions.mount(m,cut,p,z,action)
        y=api.actions.action(g,q,v,api.parent.parent.network(10),action)
        out={k:array(v) for k,v in y.items() if torch.is_tensor(v)}
        out.update(axis_a=array(g.a),axis_b=array(g.b),body=np.array(g.bound),source=array(g.keep),
             action=np.array(action),parent_digest=state["digest"].copy(),seed=np.array(self.seed))
        return out

    @torch.no_grad()
    def sheet(self,prefix,sequence,links=False,mode="selected"):
        u=self.primary
        if mode in ("LATCH","recheck","guarded"):
            return u.sheet(prefix,sequence,links,mode)
        if mode=="selected":
            mode=self.policy["chosen"]
        if mode not in ("project","paired"):
            raise ValueError("Unknown allocation policy")
        if tuple(s["frame"] for s in sequence)!=(36,40,44,48):
            raise ValueError("Require four ordered arrivals")
        engine,view=u.parent.parent._sheet(prefix)
        inputs=[]
        for sample in sequence:
            if set(sample)!={"seen","xy","known","broken","frame"}:
                raise ValueError("Invalid visible fields")
            if any(sample[k].dtype!=np.bool_ for k in ("known","broken","seen")):
                raise ValueError("Expected masks")
            seen=sample["seen"]
            xy=np.where(seen[...,None],sample["xy"],0.)
            bits=[u.tensor(sample[k] if links else np.zeros_like(sample[k]),torch.bool) for k in ("known","broken")]
            inputs.append(engine.sensor.Packet(sample["frame"],u.tensor(seen,torch.bool),u.tensor(xy),*bits))
        models=dict(calibrated=u.model("P"),kv=u.parent.model(17))
        world=(engine.mesh,engine.core,(engine.obs,"RISK",engine.config),view)
        if mode=="project":
            y=self.simple.run(*world,inputs,models,self.policy["dynamic"])
        else:
            from support17 import BudgetTrace,OriginalTrace
            prefix=BudgetTrace(*world)
            prefix.record=[]
            for packet in inputs:
                prefix.advance(packet.frame)
                prefix.observe(packet)
            w=self.synchronous.split(prefix,OriginalTrace)
            w.advance(64)
            y=self.synchronous.adjusted(prefix,models,self.policy["paired"],w.output())
        fields=("x","v","first","cause","cum","work","residual","violations","post_force","post_loss","allowance")
        return dict(mode=np.array(mode),**{k:array(y[k]) for k in fields})


class FinalSession(Stream):
    def __init__(self,a,public,state):
        self.api=a.primary
        api=a.primary.parent
        m=api.geometry
        if not np.array_equal(array(m.core),state["core"]) or not np.array_equal(array(m.edges),state["edges"]):
            raise ValueError("Mismatched initial estimate")
        p=api.hidden_state(public)
        if state["absent"].dtype!=np.bool_:
            raise ValueError("Invalid initial topology")
        est=dict(material=api.tensor(state["material"].copy()),absent=api.tensor(state["absent"].copy(),torch.bool))
        self.w=a.final.TerminalStream(m,api.rig,api.parent.network(10),p,est,api.model(15),self.api.model("A"),
                   a.policy["alarm"],a.model("A"),a.policy["terminal"])
        self.n=len(p["x"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--task",choices=("late","still","infer","X","XB",*ACTIONS),default="late")
    p.add_argument("--sample",choices=("normal","long"),default="long")
    p.add_argument("--state",type=Path)
    p.add_argument("--variant",choices=("original","joint","material","links"),default="joint")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.check:
        v=check()
        print("PASS",len(v["files"]),v["lock"])
        return
    if not args.out or args.out.exists():
        p.error("Specify an unused --out file name")
    torch.set_num_threads(3)
    a=FollowUp(args.seed,args.device)
    if args.task in ("late","still"):
        p=HERE/"example"
        data=a.motion(arrays(p/"public.npz"),p/"survey",p/args.task)
        print("Terminal evidence",data["terminal"])
    elif args.task in ("X","XB"):
        inp,measure=a.primary.parent.parent.old.stream.read_stream(HERE/"first/earlier/base/prior/sample/observed.npz")
        data=a.sheet(inp,measure,args.task=="XB")
        print("Chosen",data["mode"])
    else:
        f=HERE/"first/sample20"/args.sample
        if args.state:
            z=arrays(args.state)
        else:
            z=a.infer(arrays(f/"public.npz"),(8 if args.sample=="long" else 6,5,5),f/"survey",args.variant)
        data=z if args.task=="infer" else a.fork(z,args.task)
        print("Frozen",z["digest"])
    if "violations" in data and data["violations"].any():
        raise RuntimeError("Physics accounting failed")
    save(args.out,data)
    print("SAVED",args.out,data["x"].shape)


if __name__=="__main__":
    main()
