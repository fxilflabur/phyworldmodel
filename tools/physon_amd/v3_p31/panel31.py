"""Only after weight/analysis lock. 256 held-out families with a shared-state hold action at t=24."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import multiprocessing as mp
import math
import time
import os
import numpy as np
import torch

from common import W,S,ROOT,now,digest,read_json,save_json
import prepare
import freeze31
from fork31 import ForkedPD

N=256


def make_sim():
    assert digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")=="9c4fa199e7d29336453d9071aaa3b7bfedfd64d2c5ff434830db28e3699adfec"
    # Load only the canonical topology, avoiding 1.28 million device synchronizations during construction.
    p=ForkedPD.__new__(ForkedPD)
    p.side,p.n,p.horizon,p.device=40,1600,2.6,torch.device("cuda:0")
    with np.load(ROOT/"amd_v03_p0/data_v4/scene_0000.npz") as z:
        for name in ("x0","rest","src","dst"):
            setattr(p,name,torch.from_numpy(z[name]).cuda())
    p.nb=len(p.src)
    assert p.nb==15130
    p.xm=.5*(p.x0[p.src,0]+p.x0[p.dst,0])
    p.ym=.5*(p.x0[p.src,1]+p.x0[p.dst,1])
    return p


def schedule():
    rng=np.random.default_rng(2026122619)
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



def store_case(i,obs):
    path=S/f"data/scenes/scene_{i:04d}.npz"
    with path.open("xb") as f:
        np.savez(f,**obs)
    return path.name,digest(path)


def generate():
    locked=freeze31.check_lock()
    assert locked["status"]=="LOCKED_PRE_GENERATION"
    started=datetime.now(timezone.utc).isoformat()
    assert locked["at"]<started
    root=S/"data/scenes"
    root.mkdir(exist_ok=False)
    t0=now()
    p=make_sim()
    args=schedule()
    names=dict(strain_rates="strain_rate",load_modes="load_mode",load_angles="load_angle",ramp_times="ramp_time")
    runs=[]
    peak=0.
    begin=now()
    with ThreadPoolExecutor(max_workers=6) as pool:
        items=[]
        for off in range(0,N,32):
            t=now()
            a={k:v[off:off+32] for k,v in args.items()}
            out=p.simulate_batch(np.arange(930000+off,930032+off),hetero=.25,**a)
            seconds=now()-t
            assert all(np.isfinite(out[k]).all() for k in ["positions","hold","damage"])
            assert np.array_equal(out["positions"][:,24],out["hold"][:,0])
            peak=max(peak,float(abs(out["positions"]).max()),float(abs(out["hold"]).max()))
            runs.append(dict(offset=off,size=32,seconds=seconds))
            for j in range(32):
                obs={key:out[key][j] for key in ("positions","damage","broken","hold")}
                obs.update({dst:a[k][j] for k,dst in names.items()})
                obs.update(scene_id=off+j,mat_seed=930000+off+j)
                items.append(pool.submit(store_case,off+j,obs))
        hashes=dict(f.result() for f in items)
    assert len(hashes)==N and peak<35.
    save_json(S/"data/input_hashes.json",hashes)
    sec=now()-begin
    return dict(at=started,lock_sha=digest(W/"records/lock.json"),input_sha=digest(S/"data/input_hashes.json"),
                families=N,modes=np.bincount(args["load_modes"]).tolist(),rollout_frames=64,
                shared_prefix=24,hold_extra_frames=16,amplitude=.25,schedule_seed=2026122619,
                mat_seed_start=930000,mat_seed_stop=930256,peak=peak,setup_s=begin-t0,wall_s=sec,
                families_per_s=N/sec,steady_per_s=224/sum(x["seconds"] for x in runs[1:]),samples=runs)


def process(i):
    path=S/f"data/scenes/scene_{i:04d}.npz"
    with np.load(path) as source:
        z=dict(source)
    assert int(z["scene_id"])==i and int(z["mat_seed"])==930000+i
    assert np.array_equal(z["positions"][24],z["hold"][0])
    assert not np.any(z["broken"][:-1]&~z["broken"][1:])
    d=prepare.history(z)
    d={k:v for k,v in d.items() if k in ("res","axis","external","obs","mode","feat")}
    # Analytic post-fork reference uses a ramp ending at t0. No changed descriptor in the observed prefix.
    d["held_ext"]=d["external"].copy()
    d["held_res"]=d["res"].copy()
    control=dict(z)
    control["ramp_time"]=.12*24
    control["strain_rate"]=float(z["strain_rate"])*control["ramp_time"]/float(z["ramp_time"])
    scale,A,extra=prepare.reference(control)
    d["held_ext"][25:41]=extra[25:41]
    base=prepare.G["x0c"][prepare.BLOCKS]
    ref=base[None]+scale[24:41,None,None,None]*(base@A.T)[None]
    residual=(z["hold"][:,prepare.BLOCKS]-ref).mean(2)
    assert abs(residual[0]-d["res"][24]).max()<1e-6
    d["held_res"][25:41]=residual[1:]
    # Never expose the other branch's later trajectory through the counterfactual pack.
    d["held_res"][41:]=0.
    d["held_ext"][41:]=0.
    d["new"]=np.diff(z["broken"].sum(1),prepend=int(z["broken"][0].sum())).astype(np.int32)
    assert all(np.isfinite(x).all() for x in d.values())
    return i,d,path.name,digest(path)


def build():
    freeze31.check_lock()
    freeze31.clean("generate")
    source=read_json(W/"records/generate/generate_42.json")["result"]
    assert source["lock_sha"]==digest(W/"records/lock.json")
    assert source["input_sha"]==digest(S/"data/input_hashes.json")
    hashes=read_json(S/"data/input_hashes.json")
    torch.set_num_threads(1)
    prepare.initialize()
    data={}
    verified=set()
    start=time.monotonic()
    with mp.get_context("fork").Pool(20) as pool:
        for i,entry,name,sha in pool.imap_unordered(process,range(N)):
            assert sha==hashes[name] and i not in verified
            verified.add(i)
            if not data:
                data={k:np.empty((N,*v.shape),dtype=v.dtype) for k,v in entry.items()}
            for k,v in entry.items():
                data[k][i]=v
    assert len(verified)==256
    assert np.bincount(data["mode"]).tolist()==[64]*4
    assert np.array_equal(data["res"][:,:25],data["held_res"][:,:25])
    assert np.array_equal(data["external"][:,:25],data["held_ext"][:,:25])
    path=S/"data/blind.pt"
    assert not path.exists()
    torch.save({k:torch.from_numpy(v) for k,v in data.items()},path)
    seal=dict(at=datetime.now(timezone.utc).isoformat(),families=256,paired_prefix=24,
              lock_sha=digest(W/"records/lock.json"),heldout_sha=digest(path),
              bytes=path.stat().st_size,sha_n=len(hashes),cpu_s=time.monotonic()-start,
              strata=[64]*4,n_test_origins=1280)
    save_json(W/"records/panel.json",seal)
    print("PANEL_LOCKED",seal)


if __name__=="__main__":
    build()
