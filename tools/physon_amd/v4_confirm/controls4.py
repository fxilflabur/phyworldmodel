"""Retrain two equal-size controls through the very same four-substep STE updates."""
import os
import gc
import numpy as np
from pathlib import Path
import torch
from gate32 import W,S,R,read,digest
import core32 as C
from transformer4 import FullTransformer,CUTS,FULL
from physics4 import prepare_mesh,inputs
from window_data import FT,FS,episodes,verify_replay
from window_train import LR,EPOCHS,objective,precision,Step
from load4 import data,exact
from world4 import forecast,strict
from decide4 import study

FW=Path(os.environ["FW"])
WS=Path(os.environ["WS"])
FCHECK="7f2049f52de49b7aa8184ca3dd5e638fac78e3fd1d004f6f468b978ab9cb9254"
SEEDS=tuple(range(101,117))
CONTROL_SEEDS=SEEDS[:8]
FLAGS={"now":"current","self":"isolated"}


def pin():
    q=FT/"records/frozen.json"
    assert digest(q)==FCHECK
    lock=read(q)
    for k,h in lock["programs"].items():
        assert digest(FT/k)==h
    assert read(FW/"records/choose.json")["champion"]=="STE"
    assert lock["sources"]==digest(R/"sources.json")
    return lock


class Restricted(FullTransformer):
    def __init__(self,restriction):
        super().__init__("C")
        self.fixed=CUTS[FLAGS[restriction]]

    def encode_frame(self,history,forecast,access=FULL):
        return super().encode_frame(history,forecast,self.fixed)

    def encode_prefix(self,material,access=FULL):
        return super().encode_prefix(material,self.fixed)

    def transition(self,m,time,mat,initial,node,edge,active,root,access=FULL):
        return super().transition(m,time,mat,initial,node,edge,active,root,self.fixed)


def source_net(restriction,seed):
    assert seed in CONTROL_SEEDS
    q=pin()
    file=FS/f"models/ablate_C{restriction}_{seed}.pt"
    assert digest(file)==q["weights"][file.name]
    z=Restricted(restriction)
    z.load_state_dict(C.pack(file))
    return z.requires_grad_(False).eval().cuda(),q["weights"][file.name]


def optimize_restricted(m,old,seed,restriction,tr,dev,bs,capture):
    kind="STE"
    precision()
    n=4096
    torch.manual_seed(seed+62000)
    rng=torch.Generator(device=m.device).manual_seed(seed+63000)
    net=Restricted(restriction).cuda()
    net.load_state_dict(old.state_dict())
    fn=objective(m,tr,kind)
    valid=objective(m,dev,kind)
    start=C.now()
    step=Step(net,fn,(torch.arange(bs,device=m.device),),LR,graph=capture)
    total=0.
    losses=[]
    best=float("inf")
    for epoch in range(EPOCHS):
        net.train()
        tic=C.now()
        idx=torch.randperm(n,device=m.device,generator=rng)
        values=torch.empty(n//bs,device=m.device)
        for j,ix in enumerate(idx.split(bs)):
            values[j]=step((ix,),(epoch+j*bs/n)/EPOCHS)
        total+=C.now()-tic
        valids=[]
        net.eval()
        with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            for ix in torch.arange(512,device=m.device).split(bs):
                valids.append(valid(net,ix))
        tr_loss=float(values.mean())
        metric=float(torch.stack(valids).mean())
        assert np.isfinite(tr_loss+metric)
        if metric<best:
            best=metric
            chosen=epoch+1
            snapshot=C.cpu_state(net)
        losses.append(dict(epoch=epoch+1,train=tr_loss,valid=metric,compute=total))
        print("WINDOW",kind,seed,epoch+1,round(tr_loss,6),round(metric,6),flush=True)
    delta=sum(float((snapshot[k]-v.detach().cpu()).square().sum()) for k,v in old.state_dict().items())**.5
    assert delta>0.
    path=S/f"models/{restriction}_{seed}.pt"
    C.store(path,snapshot)
    del step,net
    gc.collect()
    return dict(kind=kind,batch=bs,epochs=EPOCHS,windows=n*EPOCHS,lr=LR,curve=losses,best=best,chosen=chosen,delta=delta,
                graph=capture,weights=digest(path),compute_s=total,wall_s=C.now()-start,rate=n*EPOCHS/total,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)



@torch.no_grad()
def pilot(seed):
    strict()
    m=prepare_mesh(C.Mesh())
    d=data("dev",0,16)
    out={}
    for tag,k in FLAGS.items():
        t=C.now()
        z,prior=source_net(tag,seed)
        net=FullTransformer("C").eval().requires_grad_(False).cuda()
        net.load_state_dict(z.state_dict())
        view=inputs(d,76)
        expected=forecast(m,net,*view,76,limit=1.,access=CUTS[k],stop=108)
        actual=forecast(m,z,*view,76,limit=1.,stop=108)
        assert exact(expected,actual)
        info=verify_replay(m,z,d,128)
        out[tag]=dict(weights=prior,identity=True,replay=info,seconds=C.now()-t)
    return dict(status="PASS",checks=out,work_units=64)


def control(tag,seed):
    assert read(R/"pilot/pilotMask_101.json")["result"]["status"]=="PASS"
    assert not (R/"lock.json").exists()
    t=C.now()
    m=prepare_mesh(C.Mesh())
    init,prior=source_net(tag,seed)
    cfg=read(FW/"records/pilot/pilotW_201.json")["result"]["setting"]
    tr,trlog=episodes(m,init,"fit",8)
    dev,devlog=episodes(m,init,"dev",1)
    fit=optimize_restricted(m,init,seed,tag,tr,dev,cfg["batch"],cfg["graph"])
    return dict(restriction=tag,seed=seed,prior=prior,fit=fit,work_units=fit["windows"],
                train=trlog,dev=devlog,elapsed_s=C.now()-t)


def reload_control(tag,seed,phase=None):
    f=S/f"models/{tag}_{seed}.pt"
    r=read(R/f"controls/{tag}_{seed}.json")["result"]["fit"]
    assert digest(f)==r["weights"]
    base=FullTransformer("C")
    base.load_state_dict(C.pack(f))
    return base.requires_grad_(False).eval().cuda(),CUTS[FLAGS[tag]],r


@torch.no_grad()
def calibrate(tag,seed):
    assert not (R/"lock.json").exists()
    return study(tag,seed,"controls",loader=reload_control)
