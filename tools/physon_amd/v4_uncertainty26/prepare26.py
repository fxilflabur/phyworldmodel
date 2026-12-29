"""Cache private supervised examples. Never include references in prediction inputs."""
import time
import sys
import torch
from torch.nn import functional as F
from setup26 import ROOT,SEEDS,SHAPES,boot,sync,watch,jsonwrite,claim,checkpoint


def pad(z,hidden,code):
    from interior19 import LIMIT
    nc,ne=LIMIT[1:]
    n,e=hidden["field"].size(1),hidden["gap"].size(1)
    assert n<=nc and e<=ne
    count=len(z["node"])
    d={}
    for k,v in z.items():
        target=nc if k in ("node","series_n") else ne
        d[k]=F.pad(v.contiguous(),(0,0)*(v.ndim-2)+(0,target-v.size(1))).half()
    d.update(field=F.pad(hidden["field"],(0,nc-n)),gap=F.pad(hidden["gap"],(0,ne-e)),
             kind=torch.full((count,),code,dtype=torch.long,device=hidden["field"].device))
    assert all(v.isfinite().all() for v in d.values())
    return d


@torch.no_grad()
def collect(app,stage,j,n,first=None):
    from acquire26 import measure
    from features26 import posterior,diagnostics
    code=j%4 if stage!="pilot" else 0
    panel=SHAPES[code]
    start=j*128
    name=f"{stage}_{j:03d}"
    config=dict(task=name,batch=2*n,seed=app.seed,shape=panel)
    sync()
    begin=time.monotonic()
    with watch("reference",2*n,**config):
        shown,wref,hidden=measure(app,stage,panel,start,n)
    with watch("parent",2*n,**config):
        prior=posterior(app,shown)
    if first is not None:
        from refine26 import reevaluate
        with watch("refinement",2*n,**config):
            prior=reevaluate(app,shown,prior,first)
    with watch("diagnostics",2*n,**config):
        features=diagnostics(app,shown,prior)
        sample=pad(features,hidden,code)
    with watch("transfer",2*n,**config):
        public={k:v.cpu() for k,v in sample.items()}
    with watch("write",2*n,**config):
        path=ROOT/"input"/stage/(name+".pt")
        digest=checkpoint(path,public)
    row=dict(config,sha=digest,file=path.name,bytes=path.stat().st_size,start=start,
             seconds=time.monotonic()-begin,
             old_mse=float((prior[0]["material"]-hidden["field"]).square().mean()),
             old_errors=float((prior[0]["absent"]!=hidden["gap"]).sum(1).float().mean()))
    row["rate"]=2*n/row["seconds"]
    print("SAMPLE",row,flush=True)
    jsonwrite(path.with_suffix(".json"),row)


def tasks(n,second=False):
    for stage,many in (("train",4096),("dev",1024)):
        if second:
            stage+="2"
        assert many%(2*n)==0 and (many//(2*n))%4==0
        for code in (3,2,0,1):
            for j in range(code,many//(2*n),4):
                yield f"{stage}_{j:03d}",(stage,j,n)


def main():
    task=sys.argv[1]
    if task=="pilot":
        with watch("load"):
            app=boot()[101]
        for j,n in enumerate((16,32,64,32,64,32,64)):
            collect(app,"pilot",j,n)
    elif task in ("collect","collect2"):
        second=task=="collect2"
        with watch("load"):
            apps=boot(seeds=SEEDS)
            from fit26 import load
            nets={s:load(s,"cuda") for s in SEEDS} if second else {}
        n=int(sys.argv[2])
        for stage,j,n in claim("data2" if second else "data",tasks(n,second)):
            seed=SEEDS[(j+j//4)%8]
            collect(apps[seed],stage,j,n,nets.get(seed))
    else:
        raise ValueError(task)


if __name__=="__main__":
    main()
