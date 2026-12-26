"""Bind weights to training receipts before scoring, and assemble observed histories for timing."""
import multiprocessing as mp
from datetime import datetime, timezone
import time
import torch
import numpy as np
from common import (W,S,SEEDS,EVAL,CENTER,ROOT,read_json,save_json,digest,pack)
import build_p1_datasets as p1


def artifacts(seed):
    for arm in ("A1","AM","AP","FL","FC","policy"):
        phase={"FL":"fm-resume","FC":"fm-resume","policy":"p-fit"}.get(arm,"a-fit")
        rec=read_json(W/f"records/{phase}/{arm}_{seed}.json")["result"]
        yield f"{arm}_{seed}.pt",rec["weights_sha"]
        if arm in ("FL","FC"):
            name=f"{arm}_{seed}.json"
            assert read_json(S/"models"/name)==rec["calibration"]
            yield name,digest(S/"models"/name)
    for mode,rec in read_json(W/f"records/fm-resume/motion_{seed}.json")["result"].items():
        yield f"motion_{mode}_{seed}.pt",rec["weights_sha"]


def history(i):
    with np.load(ROOT/"amd_v03_p0/data_v4"/f"scene_{i:04d}.npz") as z:
        s,d,x,broken,damage,l=[z[k] for k in ("src","dst","positions","broken","damage","rest")]
        a=p1.deformation_matrix(int(z["load_mode"]),float(z["load_angle"]))
        rate,rt=float(z["strain_rate"]),float(z["ramp_time"])
    damage=damage.astype(np.float32)
    deg=(np.bincount(np.concatenate([s,d]),minlength=1600)+1e-6).astype(np.float32)
    def avg(w):
        return ((np.bincount(s,weights=w,minlength=1600)+np.bincount(d,weights=w,minlength=1600))/deg).astype(np.float32)
    # Histories through t, never through the prediction horizon.
    l0=np.linalg.norm(x[:49,d]-x[:49,s],axis=-1).clip(min=1e-6)
    stretch=(l0-l)/l
    peak=np.maximum.accumulate(stretch,axis=0)
    out=[[],[],[]]
    for t in EVAL:
        vel=(x[t]-x[t-1])/.12
        nd=avg(damage[t])
        out[0].append(np.column_stack((x[t],vel,nd,5*(nd-avg(damage[t-4])),np.linalg.norm(vel,axis=-1)/5,avg(broken[t]))))
        out[1].append(np.column_stack((~broken[t],damage[t],damage[t-1],damage[t-4],stretch[t-1],stretch[t-4],peak[t],stretch[t])))
        phase=min(.12*t/rt,1.)
        out[2].append([*a.flatten(),phase,float(phase>=1.),rate,min(.12*(t+4)/rt,1.)-phase])
    return [np.array(z,dtype=np.float32) for z in out]


def main():
    start=time.perf_counter()
    seals={name:sha for seed in SEEDS for name,sha in artifacts(seed)}
    assert len(seals)==55
    for name,sha in seals.items():
        assert digest(S/"models"/name)==sha
    path=W/"records/seal.json"
    if path.exists():
        assert read_json(path)["artifacts"]==seals
    else:
        save_json(path,dict(at=datetime.now(timezone.utc).isoformat(),artifacts=seals,
                            contexts={str(s):digest(S/f"work/context_{s}.pt") for s in SEEDS},
                            selector="FC",fit_test_overlap=0))
    print("SEALED",len(seals),"files",flush=True)
    t0=time.perf_counter()
    with mp.get_context("fork").Pool(16) as jobs:
        histories=jobs.map(history,range(870,1024),chunksize=1)
    ds={k:torch.from_numpy(np.concatenate(v)) for k,v in zip(("nodes","edges","external"),zip(*histories))}
    with np.load(ROOT/"amd_v03_p0/data_v4/scene_0000.npz") as z:
        s,d,r=z["src"],z["dst"],z["rest"]
    ls,ld,lr,cm=p1.local_topology()
    bmap,nmap=p1.build_block_maps(s,d,ls,ld)
    candidates=p1.CAND_BLOCKS
    ds.update({k:torch.from_numpy(np.asarray(v)) for k,v in dict(ls=ls,ld=ld,lr=lr,cm=cm,
          blocks=[bmap[key] for key in candidates],nodes_in_patch=[nmap[key] for key in candidates],
          central_edges=[bmap[key][cm] for key in candidates]).items()})
    assert tuple(r*10+c for r,c in candidates)==CENTER
    f=S/"data/timing.pt"
    torch.save(ds,f)
    meta=dict(cpu_prepare_s=time.perf_counter()-t0,workers=16,timing_bytes=f.stat().st_size,
              history_sha=digest(f),total_s=time.perf_counter()-start)
    save_json(W/"records/history.json",meta)
    print("SEALED_HISTORY",meta,flush=True)


if __name__=="__main__":
    main()
