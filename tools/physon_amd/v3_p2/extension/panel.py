"""Prepare supplemental observations and labels on CPU. All per-example files remain on SFS."""
from pathlib import Path
import multiprocessing as mp
import time

import numpy as np
import torch

from common import ROOT,W,S,EVAL,save_json,digest,read_json,pack
from downstream import E
import prepare


def process(x):
    k,group=x
    file=E/f"data/{group}/scene_{k:04d}.npz"
    with np.load(file) as f:
        z=dict(f)
    assert int(z["mat_seed"])==820000+k and int(z["scene_id"])==k
    g=prepare.G
    s,d,r=g["src"],g["dst"],g["full_rest"]
    p,b,m=z["positions"],z["broken"],z["damage"].astype(np.float32)
    assert np.isfinite(p).all() and np.isfinite(m).all() and not np.any(b[:-1]&~b[1:])
    co=prepare.history(z)
    for name in ("local","target"):
        del co[name]
    a=prepare.p1.deformation_matrix(int(z["load_mode"]),float(z["load_angle"]))
    rate,rt=float(z["strain_rate"]),float(z["ramp_time"])
    leng=np.linalg.norm(p[:49,d]-p[:49,s],axis=-1)
    st=(leng-r)/r
    peak=np.maximum.accumulate(st,axis=0)
    deg=(np.bincount(np.concatenate([s,d]),minlength=1600)+1e-6).astype(np.float32)
    def avg(w):
        return ((np.bincount(s,weights=w,minlength=1600)+np.bincount(d,weights=w,minlength=1600))/deg).astype(np.float32)
    nodes,edges,ctrl,labels=[],[],[],[]
    for t in EVAL:
        vel=(p[t]-p[t-1])/.12
        nd=avg(m[t])
        nodes.append(np.column_stack((p[t],vel,nd,5*(nd-avg(m[t-4])),np.linalg.norm(vel,axis=-1)/5,avg(b[t]))))
        edges.append(np.column_stack((~b[t],m[t],m[t-1],m[t-4],st[t-1],st[t-4],peak[t],st[t])))
        phase=min(.12*t/rt,1.)
        ctrl.append([*a.flatten(),phase,float(phase>=1.),rate,min(.12*(t+4)/rt,1.)-phase])
        labels.append((~b[t]&b[t+4])[g["bonds"][list(prepare.CENTER)]])
    out={k:np.asarray(a,dtype=np.float32) for k,a in [("nodes",nodes),("edges",edges),("load",ctrl)]}
    out.update(ystep=np.asarray(labels),**co)
    return k,group,out,digest(file)


def main():
    now=time.perf_counter()
    torch.set_num_threads(1)
    prepare.initialize()
    with np.load(prepare.RAW/"scene_0000.npz") as f:
        prepare.G["full_rest"]=f["rest"]
    hashes=read_json(E/"data/pair_digests.json")
    n=256
    nominal=None
    stats={}
    for grp in ("nominal","stress"):
        out={}
        with mp.get_context("fork").Pool(20) as pool:
            for i,g,data,sha in pool.imap_unordered(process,((i,grp) for i in range(n))):
                assert sha==hashes[f"data/{g}/scene_{i:04d}.npz"]
                if not out:
                    out={k:np.empty((n,)+v.shape,dtype=v.dtype) for k,v in data.items()}
                for k,v in data.items():
                    out[k][i]=v
        if nominal is None:
            nominal={k:out[k].copy() for k in ("axis","mode","external","load")}
        else:
            for key in nominal:
                assert np.array_equal(out[key],nominal[key])
        assert np.bincount(out["mode"]).tolist()==[64]*4
        f=E/f"data/{grp}.pt"
        assert not f.exists()
        torch.save({k:torch.from_numpy(v) for k,v in out.items()},f)
        stats[grp]=dict(scenes=n,sha256=digest(f),bytes=f.stat().st_size,
                       modes=np.bincount(out["mode"]).tolist(),origins=n*8)
        del out
    with np.load(prepare.RAW/"scene_0000.npz") as f:
        ls,ld,lr,cm=prepare.p1.local_topology()
        bm,nm=prepare.p1.build_block_maps(f["src"],f["dst"],ls,ld)
    candidates=prepare.p1.CAND_BLOCKS
    top=dict(ls=ls,ld=ld,lr=lr,cm=cm,blocks=[bm[key] for key in candidates],
             nodes_in_patch=[nm[key] for key in candidates],central_edges=[bm[key][cm] for key in candidates])
    torch.save({k:torch.from_numpy(np.asarray(v)) for k,v in top.items()},E/"data/topology.pt")
    stats.update(independent_pairs=n,topology_sha=digest(E/"data/topology.pt"),cpu_s=time.perf_counter()-now)
    save_json(W/"records/panel.json",stats)
    print("PANEL READY",stats)


if __name__=="__main__":
    main()
