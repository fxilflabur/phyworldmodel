"""CPU single pass. Build 10x10 dynamics histories and independent 36-block selector supervision."""
import argparse
import io
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from common import (W,S,ROOT,P1_FILE,CENTER,SPLITS,EVAL,H,ALPHA,BETA,digest,pack,save_json)
import build_p1_datasets as p1

RAW = ROOT / "amd_v03_p0/data_v4"
BLOCKS = np.arange(1600).reshape(10,4,10,4).transpose(0,2,1,3).reshape(100,16)
G = {}


def initialize():
    with np.load(RAW/"scene_0000.npz") as z:
        src,dst,rest,x0=[z[k] for k in ("src","dst","rest","x0")]
    ls,ld,lr,center = p1.local_topology()
    bmaps,nmaps=p1.build_block_maps(src,dst,ls,ld)
    p1._init_worker(src,dst,rest,x0,ls,ld,lr,bmaps,nmaps)
    edges = {(int(a),int(b)):i for i,(a,b) in enumerate(zip(src,dst))}
    idx = [(int(a)//12-4)*4+int(a)%12-4 for a in ls[center]]
    jdx = [(int(a)//12-4)*4+int(a)%12-4 for a in ld[center]]
    bonds = np.array([[edges[int(ns[a]),int(ns[b])] for a,b in zip(idx,jdx)] for ns in BLOCKS])
    assert all(np.array_equal(bonds[r*10+c],bmaps[r,c][center]) for r,c in p1.CAND_BLOCKS)
    G.update(src=src,dst=dst,bonds=bonds,rest=rest[bonds],x0=x0,x0c=x0-x0.mean(0),center=center)


def reference(z):
    A = p1.deformation_matrix(int(z["load_mode"]),float(z["load_angle"]))
    amp, ramp = float(z["strain_rate"]), float(z["ramp_time"])
    # The affine reference is computed from the announced loading plan only.
    g,v=0.,0.
    scale=[0.]
    for sub in range(1,257):
        goal = amp * min(.03*sub/ramp,1.)
        v=(v+(.03*(4*(goal-g)-.6*v)))*(1-.35*.03)
        g+=.03*v
        if sub%4==0:
            scale.append(g)
    scale = np.array(scale,dtype=np.float32)
    clock = .12*np.arange(65,dtype=np.float32)
    phase=np.minimum(clock/ramp,1.)
    desc=np.stack([scale*10, np.diff(scale,prepend=0)*100, phase, (phase>=1).astype(float),
                   amp*(1-phase)*10, np.full(65,amp*10), np.full(65,A[0,0]),
                   np.full(65,A[1,1]),np.full(65,A[0,1]),np.full(65,ramp/6.)],axis=-1)
    return scale,A,desc.astype(np.float32)


def lag(x,k):
    return x[np.maximum(np.arange(len(x))-k,0)]


def history(z):
    P=z["positions"].astype(np.float32)
    bonds=G["bonds"]
    B=z["broken"][:,bonds]
    D=z["damage"][:,bonds].astype(np.float32)
    vec=P[:,G["dst"][bonds]]-P[:,G["src"][bonds]]
    st=np.linalg.norm(vec,axis=-1)/G["rest"]-1
    active=~B
    ds=st-lag(st,1)
    dd=D-lag(D,1)
    dn=D-lag(D,4)
    n=active.sum(-1).clip(min=1)
    def avg(a):
        return ((a*active).sum(-1)/n).astype(np.float32)
    def mx(a):
        return np.where(active,a,-1e3).max(-1).clip(min=0)
    top=np.sort(np.where(active,st,-1e3),axis=-1)[...,-5:].clip(min=0)
    vals=[avg(st)*18,avg(np.abs(st))*18, np.sqrt(avg(st**2))*18,mx(st)*12,
          mx(np.abs(st))*12,(st.max(-1)-st.min(-1))*8,np.abs(st).max(-1)*10,
          avg(D)*200,mx(D)*50,D.mean(-1)*5,B.mean(-1)*8,
          avg(dd)*1500,mx(dd)*350,avg(dn)*500,mx(dn)*100,avg(ds)*300,mx(ds)*100,
          mx(-ds)*100,avg(ds**2)**.5*200,avg(st-lag(st,4))*100,
          avg((st>.05).astype(np.float32))*5, avg((st>.06).astype(np.float32))*10,
          avg((st>.07).astype(np.float32))*20,avg((D>0).astype(np.float32))*3,
          top[...,0]*14,top[...,3]*14,(top[...,-1]-top[...,0])*40,
          mx((st+4*ds))*12,mx(np.maximum(st,0)*np.maximum(dd,0))*5000,
          (B & ~lag(B,1)).sum(-1), (B & ~lag(B,4)).sum(-1)*.5,
          avg(np.abs(ds))*300]
    pooled=np.stack(vals,axis=-1).clip(-20.,20.).astype(np.float32)
    # Separate rankings from unclamped physical values. Prior v0.2 includes already broken bonds.
    ranks=np.stack((np.abs(st).max(-1),mx(np.abs(st))),axis=-1)
    scale,A,ext=reference(z)
    base=G["x0c"][BLOCKS]
    shape=base @ A.T
    affine=base[None]+scale[:,None,None,None]*shape[None]
    observed=P[:,BLOCKS]
    residual=observed-affine
    coarse=residual.mean(2)
    centers=observed.mean(2)
    ed=np.array(EVAL)
    ids=np.array(CENTER)
    # Local residuals are measured in known external coordinates, not in a drifting frame.
    sub=residual[:,ids]
    pos=sub[ed]
    vel=pos-sub[ed-1]
    acc=vel-(sub[ed-1]-sub[ed-2])
    local=np.concatenate([pos*20.,vel*220.,acc*1600.,np.broadcast_to(
        (base[ids]-base[ids].mean(1,keepdims=True))[None]/2.,pos.shape)],-1)
    targets=np.stack([sub[ed+h]-pos for h in H],axis=2)
    return dict(res=coarse,obs=centers,feat=pooled,external=ext,axis=shape.mean(1),
                ranks=ranks[ed][:,ids],mode=np.array(int(z["load_mode"])),
                local=local.astype(np.float32),target=targets.astype(np.float32))


def scene(i):
    f=RAW/f"scene_{i:04d}.npz"
    with np.load(f) as src:
        z={k:src[k] for k in src.files}
    assert int(z["scene_id"])==i and int(z["mat_seed"])==100000+i
    for k in ("x0","src","dst"):
        assert np.array_equal(z[k],G[k])
    coarse=history(z)
    assert all(np.isfinite(v).all() for v in coarse.values())
    if i in (0,607,608,715,716,792,793,869,870,1023):
        for t in (6,24,48):
            changed=dict(z)
            for k in ("positions","damage","broken"):
                x=z[k].copy()
                if k=="broken":
                    x[t+1:]=~x[t+1:]
                else:
                    x[t+1:]=0.
                changed[k]=x
            diff=history(changed)
            for k in ("res","obs","feat","external"):
                assert np.array_equal(coarse[k][:t+1],diff[k][:t+1])
            for k in ("ranks","local"):
                assert np.array_equal(coarse[k][EVAL.index(t)],diff[k][EVAL.index(t)])
    policy=None
    if 608<=i<716:
        nx,ex,_,ys,_,meta,*_=p1._extract_patches_from_scene(z,EVAL,i,False)
        policy=dict(nx=nx,ex=ex,ystep=ys,meta=meta)
    return i,coarse,policy,digest(f)


def fit_stretch(p1pack):
    # Fit in float64 on active patch keys of 608 fit scenes only. Histogram keeps FP16 stretch values exact.
    hist=np.zeros((2,65536),dtype=np.float64)
    m=p1pack["train_meta"][:,0].numpy()
    assert (m[:608*48]<608).all() and (m[608*48:]>=608).all()
    for i in range(0,608*48,512):
        sl=slice(i,min(i+512,608*48))
        ex=p1pack["train_ex"][sl].numpy()
        sel=ex[:,:,0]>.5
        x=ex[:,:,2].view(np.uint16)[sel]
        y=p1pack["train_ystep"][sl].numpy()[sel]
        hist[0]+=np.bincount(x,minlength=65536)
        hist[1]+=np.bincount(x[y>0],minlength=65536)
    ok=hist[0]>0
    n,y=hist[:,ok]
    x=np.arange(65536,dtype=np.uint16).view(np.float16)[ok].astype(np.float64)/5
    X=np.stack([x,np.ones_like(x)],1)
    theta=np.array([120.,-9.])
    for _ in range(40):
        prob=1/(1+np.exp(-np.clip(X@theta,-50,50)))
        step=np.linalg.solve(X.T@((n*prob*(1-prob))[:,None]*X),X.T@(n*prob-y))
        theta-=step
        if np.abs(step).max()<1e-9:
            break
    assert 0<theta[0]<500 and -35<theta[1]<0
    return dict(slope=theta[0],bias=theta[1],train_n=int(n.sum()),train_pos=int(y.sum()))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=24)
    a=parser.parse_args()
    started=time.perf_counter()
    torch.set_num_threads(1)
    out=S/"data"
    out.mkdir(exist_ok=True,parents=True)
    assert not (out/"dataset.json").exists()
    assert len(list(RAW.glob("scene_*.npz")))==1024
    initialize()
    p_file=digest(P1_FILE)
    assert p_file=="4084bf59ae716e8fcaa242e23fcc8b249aceafe50f106587f231ab1067ee9d22"
    p=pack(P1_FILE)
    fit=fit_stretch(p)
    print("fit",fit,"elapsed",time.perf_counter()-started,flush=True)
    data,pol,manifest={},{},{}
    with mp.get_context("fork").Pool(a.workers) as pool:
        for count,(i,co,po,fh) in enumerate(pool.imap_unordered(scene,range(1024),chunksize=1),1):
            if not data:
                data={k:np.empty((1024,)+v.shape,dtype=v.dtype) for k,v in co.items()}
            for k,v in co.items():
                data[k][i]=v
            if po is not None:
                if not pol:
                    pol={k:np.empty((108,)+v.shape,dtype=v.dtype) for k,v in po.items()}
                for k,v in po.items():
                    pol[k][i-608]=v
            manifest[f"scene_{i:04d}.npz"]=fh
            if count%128==0:
                print("scan",count,"s",round(time.perf_counter()-started,2),flush=True)
    assert len(manifest)==1024
    assert np.array_equal(pol["meta"][:,:,0],np.broadcast_to(np.arange(608,716)[:,None],(108,288)))
    assert np.array_equal(pol["meta"][0,:,2],np.tile(CENTER,8))
    assert np.array_equal(pol["meta"][0,:,1],np.repeat(EVAL,36))
    assert np.array_equal(p["center_bond_mask"].numpy(),G["center"])
    # P1 patch builder and coarse builder must agree on the same physical active bonds.
    for key,m,ex in (("policy",pol["meta"].reshape(-1,3),pol["ex"].reshape(-1,*pol["ex"].shape[2:])),
                     ("test",p["test_meta"].numpy(),p["test_ex"].numpy())):
        nx=len(ex)//36
        assert nx in (864,1232)
        assert np.array_equal(m[:,2],np.tile(CENTER,nx))
        j=np.arange(0,len(m),7)
        aex=ex[j][:,G["center"]]
        high=np.max(np.abs(aex[:,:,2].astype(np.float32)/5)*aex[:,:,0],axis=1)
        ref=data["ranks"][m[j,0],m[j,1]//6-1,np.searchsorted(CENTER,m[j,2]),1]
        assert np.max(np.abs(high-ref))<.0001
    torch.save({k:torch.from_numpy(v) for k,v in data.items()},out/"coarse.pt")
    torch.save({k:torch.from_numpy(v.reshape(-1,*v.shape[2:])) for k,v in pol.items()},out/"policy.pt")
    save_json(out/"inputs.json",manifest)
    sizes={f.name:[f.stat().st_size,digest(f)] for f in (out/"coarse.pt",out/"policy.pt",out/"inputs.json")}
    summary=dict(scene_count=1024,ids=SPLITS,params=fit,plan="608/108/77/77/154",origins=EVAL,horizons=H,
                 affine_coefficients=[ALPHA,BETA],shapes={k:list(v.shape) for k,v in data.items()},p1_sha256=p_file,
                 workers=a.workers,seconds=time.perf_counter()-started,files=sizes,perturbation_tests=30,
                 center_keys=int(G["center"].sum()),policy_patches=int(pol["meta"].shape[0]*288),
                 modes={k:np.bincount(data["mode"][a:b],minlength=4).tolist() for k,(a,b) in SPLITS.items()})
    save_json(out/"dataset.json",summary)
    save_json(W/"records/dataset.json",summary)
    print("P2_DATA_READY",summary,flush=True)


if __name__=="__main__":
    main()
