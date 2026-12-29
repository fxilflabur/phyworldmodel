"""Additional synthetic stress tests. They cannot trigger or replace a primary gate."""
import sys,torch,time
import numpy as np
from common import ROOT,RECEIPT,SEEDS,runtime,sha,save,write,timed,HERE

PANELS={"ensemble":dict(base=64,joint=64),"geometry":dict(base=64,long=64)}


@torch.no_grad()
def extra(kind,mode):
    assert mode in ("pilot","verify")
    pilot=mode=="pilot"
    seeds=(101,) if pilot else SEEDS
    root=RECEIPT/"extra"
    root.mkdir()
    with timed("load"):
        apps={s:runtime(s) for s in seeds}
        if kind=="ensemble":
            from hypotheses22 import experiment
        elif kind=="geometry":
            from refine22 import experiment
        else:
            raise ValueError(kind)
    n=8 if pilot else 32
    shards=[]
    for panel,total in PANELS[kind].items():
        for start in range(0,n if pilot else total,n):
            rows,meta=[],[]
            with timed(kind,len(seeds)*2*n,panel=panel,start=start):
                for seed in seeds:
                    data,info=experiment(apps[seed],panel,mode,start,n)
                    assert all(v.shape==(n*2,) and np.isfinite(v).all() for v in data.values())
                    assert info["residual"]<=2.e-5
                    rows.append(data)
                    meta.append(dict(seed=seed,**info))
                arrays={k:np.stack([v[k] for v in rows]) for k in rows[0]}
                path=root/f"{panel}_{start:04d}.npz"
                save(path,arrays)
                shards.append(dict(panel=panel,start=start,n=n,info=meta,filename=path.name,sha=sha(path)))
                if pilot:
                    print("CHECK",kind,panel,{k:round(float(v.mean()),7) for k,v in arrays.items() if
                          k.endswith(("_position","_mean","_mass","_brier")) or k in ("angular","center","linear","mass","energy_change","dead_mid","domain_shift")},flush=True)
    write(root/"index.json",dict(kind=kind,mode=mode,seeds=list(seeds),sources=sha(HERE/"sources.json"),items=shards))


if __name__=="__main__":
    extra(sys.argv[1],sys.argv[2])
