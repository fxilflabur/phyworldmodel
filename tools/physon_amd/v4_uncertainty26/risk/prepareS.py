"""Generate independent FT26S inputs and held-out supervision."""
import torch
import sys
import time
from baseS import boot,watch,HOME,SEEDS,claim,checkpoint,jsonwrite,acquire,jobs


@torch.no_grad()
def collect(app,models,stage,panel,condition,j,n):
    from featuresS import project,targets
    key=f"{stage}_{j:02d}"
    meta=dict(key=key,seed=app.seed,panel=panel,condition=condition,batch=2*n)
    start=time.monotonic()
    with watch("acquire",2*n,**meta):
        shown,ref,_=acquire(app,stage,panel,condition,j,n)
    with watch("predict",2*n,**meta):
        model,paths,x,idx,sharp=project(app,shown,models)
    with watch("targets",2*n,**meta):
        y,audit=targets(shown[4],model,paths,idx,ref.finish())
        arrays={k:v.half() for k,v in x.items()}
        arrays.update({k:y[k] for k in ("eligible","actual","state_cost","gram","valid","unfiltered","total",
                      "truth","tp","pred","position","dynamic","support","leakage")})
        arrays.update(weights=model["weights"],sharp=sharp,costs=model["costs"])
        assert all(v.isfinite().all() for v in arrays.values())
    with watch("transfer",2*n,**meta):
        out={k:v.cpu() for k,v in arrays.items()}
    with watch("write",2*n,**meta):
        path=HOME/"input"/(key+".pt")
        digest=checkpoint(path,out)
    info=dict(meta,audit=audit,sha=digest,bytes=path.stat().st_size,
              coverage=[int(y["actual"].sum()),int(y["truth"][:,0].sum())],seconds=time.monotonic()-start)
    print("CACHE",info,flush=True)
    jsonwrite(path.with_suffix(".json"),info)


def main():
    if sys.argv[1]=="pilot":
        with watch("load"):
            apps,nets=boot((101,))
        for j,n in enumerate((16,32,64,64)):
            collect(apps[101],nets[101],"pilot","square","normal",j,n)
    elif sys.argv[1]=="collect":
        with watch("load"):
            apps,nets=boot()
        for stage,panel,condition,j,n in claim("risk_cache",jobs()):
            seed=SEEDS[(j+3*(j//4))%8] if stage=="train" else SEEDS[j]
            collect(apps[seed],nets[seed],stage,panel,condition,j,n)
    else:
        raise ValueError(sys.argv[1])


if __name__=="__main__":
    main()
