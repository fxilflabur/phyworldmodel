"""Unpublished runtime checks. Run in an isolated CPU process using only the submitted ZIP."""
from pathlib import Path
import os
import sys
import tempfile
import zipfile
import argparse
import hashlib
import json
import time
import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
META=ROOT/"results/amd_v04_transferlab/package.json"


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("An invalid public input was accepted")


def exposure_check(api,f):
    from transfer20 import read_packet,arrays,DATES
    p=arrays(f/"public.npz")
    est=api.parent.infer(p,f/"survey")
    on=api.track(p,est)
    off=api.track(p,est)
    reject(lambda:on.frame(20,*read_packet(f/"kick",20)))
    active=[]
    for t in DATES:
        a=on.frame(t,*read_packet(f/"kick",t))
        b=off.frame(t,*read_packet(f/"still",t))
        active.append(int(a["monitor"][0,0]))
        reject(lambda:on.frame(t,*read_packet(f/"kick",t)))
        if t<50:
            for key in ("x","v","monitor","local"):
                np.testing.assert_array_equal(a[key],b[key])
        assert not b["local"].any()
    y=on.finish()
    z=off.finish()
    reject(on.finish)
    assert not y["violations"].any() and not z["violations"].any()
    assert not np.array_equal(y["x"][:,-1],z["x"][:,-1])
    assert active[:4]==[0]*4 and any(active[4:])
    print("PASS motion, repeated packet, onset at 50, committed updates",active,flush=True)


def tangent_check(api):
    from transfer20 import arrays,HOME
    from consistency20 import operators,forward_terms,adjoint
    torch.manual_seed(1034)
    m=api.domain((6,5,5))[0]
    public=api.public(m,arrays(HOME/"sample20/normal/public.npz"))
    ops=operators(m,public,api.parent.parent.network(10),torch.full((1,36),.5))
    ops=[v.double() if v.dtype==torch.float32 else v for v in ops]
    z=torch.rand(1,len(m.edges),dtype=torch.double,requires_grad=True)
    y,support,tape=forward_terms(ops,z,m.edges)
    multiplier=torch.randn_like(y)
    reference=torch.autograd.grad((y*multiplier).sum(),z)[0]
    with torch.no_grad():
        actual=adjoint(ops,support,tape,m.edges,multiplier).sum((2,3))
    torch.testing.assert_close(reference,actual,rtol=1.e-8,atol=1.e-12)
    print("PASS full signed probe sensitivity, maximum absolute error",float((reference-actual).abs().max()),flush=True)


def verify_branch(api,folder):
    from transfer20 import arrays,PULSE,read_packet,checksum,ACTIONS
    p=arrays(folder/"public.npz")
    shape=(8,5,5)
    state=api.infer(p,shape,folder/"survey")
    assert state["material"].shape==(1,54) and state["prob"].shape==(1,365)
    reject(lambda:api.infer(dict(p,gap=state["absent"]),shape,folder/"survey"))
    reject(lambda:api.infer(dict(p,shell=np.maximum(0,p["shell"])),shape,folder/"survey"))
    reject(lambda:api.fork(dict(state,material=state["material"]+.001),"strike"))
    reject(lambda:api.fork(dict(state,seed=np.array(102)),"cycle"))
    reject(lambda:api.fork(state,"unsupported"))
    frames=[]
    for t in PULSE:
        rgb,z=read_packet(folder/"survey",t)
        frames.append((t,np.zeros_like(rgb),np.zeros_like(z)))
    reject(lambda:api.infer(p,shape,frames[::-1]))
    blank=api.infer(p,shape,frames)
    assert not blank["coverage"].any() and np.array_equal(blank["prob"],blank["uncertain"])
    assert np.allclose(blank["material"],api.policy["prior"]["mean"])
    ix=checksum(state)
    for name in ACTIONS:
        y=api.fork(state,name,True,True)
        assert str(y["parent_digest"])==ix==checksum(state) and not y["violations"].any()
        assert y["x"].shape==(1,41,(231 if name=="notch" else 236),3)
        assert np.array_equal(state["ids"],y["source"][np.isin(y["source"],state["ids"])])
        assert not (y["pair"]*(y["first"][:,None]<=np.arange(160)[None,:,None])).any()
        assert (y["budget"][...,0]-y["budget"][...,1]).max()<1.e-4
        assert y["loss"].min()>=0 and y["loss"].max()<=1
    print("PASS frozen core, masked priors, actuator isolation and 5 actions",ix,flush=True)


def exercise(home,all_seeds):
    sys.path.insert(0,str(home))
    from transfer20 import Transfer,arrays
    f=home/"sample20"
    records=[]
    for k in (range(101,109) if all_seeds else [101]):
        start=time.perf_counter()
        api=Transfer(k)
        assert api.device.type=="cpu"
        if not all_seeds:
            exposure_check(api,f/"motion")
            verify_branch(api,f/"long")
            tangent_check(api)
        else:
            state=api.infer(arrays(f/"long/public.npz"),(8,5,5),f/"long/survey")
            motion=api.motion(arrays(f/"motion/public.npz"),f/"motion/survey",f/"motion/kick")
            v=api.fork(state,"notch")
            assert not motion["violations"].any() and not v["violations"].any()
        initial,seq=api.parent.parent.old.stream.read_stream(home/"earlier/base/prior/sample/observed.npz")
        y=api.sheet(initial,seq,all_seeds and k%2==0)
        assert not y["violations"].any() and (y["allowance"][...,0]-y["allowance"][...,1]).max()<.001
        assert not (y["post_force"]*(y["first"][:,None]<=np.arange(192,256)[None,:,None])).any()
        if all_seeds:
            assert set(api.modules)==set("ABPVE")
            records.append(dict(seed=k,part="XB" if k%2==0 else "X",models=sorted(api.modules),
                           elapsed_s=time.perf_counter()-start,digest=str(state["digest"]),
                           trigger=int(motion["monitor"][...,0].sum()),violations=0))
            print("CPU",k,records[-1],flush=True)
        else:
            alt=[dict(a,known=np.ones_like(a["known"]),broken=np.ones_like(a["broken"])) for a in seq]
            check=api.sheet(initial,alt,False)
            for key in ("x","first","post_force","post_loss","allowance"):
                np.testing.assert_array_equal(check[key],y[key])
            reject(lambda:api.sheet(initial,seq[::-1],True))
            print("PASS X is invariant to withheld bond information, no post-cut forces")
    return records


if __name__=="__main__":
    assert __debug__ and sys.flags.isolated
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--all",action="store_true")
    p.add_argument("--record",type=Path)
    args=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    torch.set_num_threads(3)
    meta=json.loads(META.read_text(encoding="utf8"))
    f=args.archive/meta["name"]
    assert hashlib.sha256(f.read_bytes()).hexdigest()==meta["sha"]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        home=root/"physon-transfer"
        with zipfile.ZipFile(f) as z:
            assert all((root/k).resolve().is_relative_to(home) for k in z.namelist())
            z.extractall(root)
        rows=exercise(home,args.all)
    if args.record:
        assert args.all
        with args.record.open("x",encoding="utf8",newline="") as f:
            json.dump(dict(source="demo",device="cpu",threads=3,rows=rows,package=meta["sha"],
                           script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                      f,allow_nan=False,indent=2)
            f.write("\n")
