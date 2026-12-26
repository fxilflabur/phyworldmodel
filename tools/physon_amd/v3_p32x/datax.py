"""Independent balanced sources for the SE-inspired diagnostics. No P3.2 holdout reader."""
from pathlib import Path
import hashlib
import math
import os
import time
import numpy as np
import torch
import core32 as C
from teacher32 import Reference
from run32 import configure
from concurrent.futures import ThreadPoolExecutor

P32=Path(os.environ.get("P32",C.HERE))
S32=Path(os.environ.get("S32",C.S.parent/"amd_v03_p32_20261226"))
PARENT_SHA="d59d9063ee685816d6b5fc4f6cb20753588343c24539f52c8c480afec53fdcc5"
FIELDS=("x","v","first","damage","axis","rate","ramp","A","mode")
CONFIG=2026122801
FIRST=1290000
SIZE=256


def parent():
    f=P32/"records/freeze.json"
    assert C.digest(f)==PARENT_SHA
    lock=C.read_json(f)
    for name,h in lock["programs"].items():
        assert C.digest(P32/name)==h
    assert C.digest(C.W/"src/launch.py")==lock["programs"]["src/launch.py"]
    return lock


def restored(arm,seed):
    from regions32 import frozen
    from fit32 import STAGES,MODELS
    lock=parent()
    p=S32/f"models/{arm}_{seed}.pt"
    f=p.with_suffix(".json")
    for file in (p,f):
        assert C.digest(file)==lock["weights"][file.name]
    settings=C.read_json(f)
    assert settings["arm"]==arm and settings["seed"]==seed
    model=C.pack(p)
    layers=[]
    for name,ctor in zip(STAGES,MODELS):
        head=ctor()
        head.load_state_dict(model[name])
        layers.append(head.eval().requires_grad_(False).cuda())
    return (frozen(arm,seed),*layers),settings


def schedule(rseed=CONFIG,N=SIZE):
    """Same P0 sampling law as teacher32.schedule, entirely new draws."""
    assert N%4==0
    rng=np.random.default_rng(rseed)
    m=np.tile(np.arange(4),N//4)
    rng.shuffle(m)
    def uniform(lo,hi):
        return rng.uniform(lo,hi,N).astype(np.float32)
    args=dict(strain_rates=uniform(.056,.082),ramp_times=uniform(4.2,6.8),
              stiffness_scales=uniform(.90,1.1),crit_scales=uniform(.66,.85),notch_lens=uniform(.2,.4),
              load_modes=m,load_angles=np.zeros(N,dtype=np.float32),notch_angles=np.zeros(N,dtype=np.float32),
              notch_xs=np.zeros(N,dtype=np.float32),notch_ys=np.zeros(N,dtype=np.float32))
    for i,mode in enumerate(m):
        if mode<=1:
            edge=float(rng.choice([-1.,1.]))
            pos=rng.uniform(.32,.68)
            x,y=(edge,pos) if mode==0 else (pos,edge)
            angle=rng.uniform(-.35,.35)
        elif mode==2:
            x,y=rng.uniform(.35,.65,2)
            angle=rng.uniform(-math.pi/2,math.pi/2)
        else:
            theta=rng.uniform(-.62,.62)+rng.choice([0.,math.pi/2])
            args["load_angles"][i]=theta
            x,y=rng.uniform(.34,.66,2)
            angle=theta+math.pi/2+rng.uniform(-.25,.25)
        args["notch_angles"][i],args["notch_xs"][i],args["notch_ys"][i]=angle,x,y
    return args


def material(ids,params):
    # This reproduces the generator law; only called by generation or privileged diagnostics.
    stiffness=np.empty((len(ids),C.E),np.float32)
    crit=np.empty_like(stiffness)
    for i,idx in enumerate(ids):
        rng=np.random.default_rng(int(idx))
        stiffness[i]=float(params["stiffness_scales"][i])*(1.+.25*rng.uniform(-1.,1.,C.E))
        crit[i]=.095*float(params["crit_scales"][i])*(1.+.25*rng.uniform(-1.,1.,C.E))
    return dict(k=torch.from_numpy(stiffness)*2,crit=torch.from_numpy(crit))


def check_answer(m,z,truth):
    # Verify two material fields against the generated reference, across every bond.
    c=truth["crit"].to(m.device)
    true_k=truth["k"].to(m.device)
    for j in (63,107,139,182,233):
        stretch=m.geometry(z["x"][:,j])[0]
        active=z["first"]>j
        assert torch.equal((true_k*stretch*active).half(),z["mag"][:,j])
        # Damage to date cannot exceed 256*.075*.45*max(crit)<1 before the stretch limit.
        assert torch.equal((stretch>c)&active,z["first"]==j+1)


def persist(path,host):
    t=time.perf_counter()
    C.store(path,host)
    return dict(name=path.name,sha=C.digest(path),size=path.stat().st_size,write_hash_s=time.perf_counter()-t)


@torch.no_grad()
def make(job,*,rseed=CONFIG,start=FIRST,size=SIZE,tag="dev",with_material=True):
    assert C.digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")==C.SOLVER_HASH
    configure()
    mesh=C.Mesh()
    ref=Reference(mesh)
    args=schedule(rseed,size)
    assert 0<=job<size//64 and size%64==0
    begin=C.now()
    files=[]
    samples=[]
    pending=[]
    modes=np.zeros(4,dtype=int)
    with ThreadPoolExecutor(2) as pool:
        for offset in range(64*job,64*(job+1),16):
            while len(pending)>=2:
                files.extend(w.result() for w in pending.pop(0))
            sl=slice(offset,offset+16)
            params={k:v[sl] for k,v in args.items()}
            ids=np.arange(start+offset,start+offset+16)
            t0=C.now()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            z=ref.simulate_batch(ids,**params)
            b.record()
            t1=C.now()
            assert torch.isfinite(z["x"]).all() and torch.isfinite(z["v"]).all()
            modes+=np.bincount(params["load_modes"],minlength=4)
            z["mode"]=torch.as_tensor(params["load_modes"],device=mesh.device)
            truth=material(ids,params)
            check_answer(mesh,z,truth)
            # Only whole frames at or before 32 can initialize a rollout. Retain native clock indexing.
            z["damage"]=z["damage"][:,:129].contiguous()
            t2=C.now()
            host={k:torch.empty_like(z[k],device="cpu",pin_memory=True) for k in FIELDS}
            for k,v in host.items():
                v.copy_(z[k],non_blocking=True)
            t3=C.now()
            stem=f"{tag}_{offset:04d}.pt"
            tasks=[pool.submit(persist,C.S/"data"/stem,host)]
            if with_material:
                tasks.append(pool.submit(persist,C.S/"oracle"/("material_"+stem),truth))
            pending.append(tasks)
            samples.append(dict(n=16,compute_s=t1-t0,cuda_ms=a.elapsed_time(b),check_s=t2-t1,copy_s=t3-t2))
            del z,host
        files.extend(w.result() for tasks in pending for w in tasks)
    secs=C.now()-begin
    return dict(tag=tag,job=job,config=rseed,first=start+64*job,n=64,files=files,samples=samples,seconds=secs,
                rate=64/secs,steady=48/sum(s["compute_s"] for s in samples[1:]),modes=modes.tolist(),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


def join(files,fields):
    parts=[C.load_part(f,keep=fields) for f in files]
    return {k:torch.cat([b[k] for b in parts]) for k in fields}


def calibration_data():
    index=parent()["train_data"]
    files=[S32/f"data/cal_{i:04d}.pt" for i in range(0,64,16)]
    for f in files:
        assert C.digest(f)==index[f.name]
    return join(files,FIELDS)


def load_dev(batch,truth=False):
    assert batch in range(4)
    lock=C.read_json(C.RECORDS/"panelx.json")
    files=[]
    for j in range(batch*64,(batch+1)*64,16):
        p=C.S/(f"oracle/material_dev_{j:04d}.pt" if truth else f"data/dev_{j:04d}.pt")
        assert C.digest(p)==lock["files"][p.name]
        files.append(p)
    return join(files,("k","crit") if truth else FIELDS)
