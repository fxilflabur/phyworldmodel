"""Generate matched held-out material heterogeneity pairs using the frozen P0 solver."""
import math
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import numpy as np
import torch
from common import ROOT,W,digest,now,save_json
from downstream import E,PRIMARY
from pd_reference_v4 import Peridynamic2DV4

N=256


def make_sim():
    assert digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")=="9c4fa199e7d29336453d9071aaa3b7bfedfd64d2c5ff434830db28e3699adfec"
    # Load only the canonical topology, avoiding 1.28 million device synchronizations during construction.
    p=Peridynamic2DV4.__new__(Peridynamic2DV4)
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
    rng=np.random.default_rng(2026122608)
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


def save_case(kind,case,d):
    # Store no latent per-bond ground-truth parameters or labels outside the private SFS run.
    path=E/"data"/kind/f"scene_{case:04d}.npz"
    with path.open("xb") as f:
        np.savez(f,**d)
    return str(path.relative_to(E)),digest(path)


def generate():
    started=now()
    sim=make_sim()
    sched=schedule()
    values={}
    names=dict(load_modes="load_mode",load_angles="load_angle",strain_rates="strain_rate",ramp_times="ramp_time")
    for group in ("nominal","stress"):
        (E/"data"/group).mkdir()
    t=now()
    timings=[]
    peak=0.
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures=[]
        for k in range(0,N,64):
            sl=slice(k,k+64)
            seeds=np.arange(820000+k,820000+k+64)
            args={a:v[sl] for a,v in sched.items()}
            for group,hetero in (("nominal",.25),("stress",.40)):
                t0=now()
                result=sim.simulate_batch(seeds,hetero=hetero,**args)
                elapsed=now()-t0
                assert np.isfinite(result["positions"]).all() and np.isfinite(result["damage"]).all()
                peak=max(peak,float(np.abs(result["positions"]).max()))
                timings.append(dict(start=k,group=group,seconds=elapsed,scenes=64))
                for j in range(64):
                    d={a:result[a][j] for a in ("positions","damage","broken")}
                    d.update({name:args[key][j] for key,name in names.items()})
                    d.update(scene_id=j+k,mat_seed=int(seeds[j]))
                    futures.append(pool.submit(save_case,group,k+j,d))
        values.update(f.result() for f in futures)
    assert len(values)==512 and peak<35.
    save_json(E/"data/pair_digests.json",values)
    duration=now()-t
    return dict(independent_pairs=N,runs=len(values),max_abs_position=peak,
                run_digest=digest(E/"data/pair_digests.json"),generator_seed=2026122608,
                samples=timings,prep_s=t-started,wall_s=duration,total_per_s=512/duration,
                steady_per_s=448/sum(z["seconds"] for z in timings[1:]),
                peak_MiB=torch.cuda.max_memory_allocated()/2**20)
