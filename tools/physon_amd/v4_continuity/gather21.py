"""Build paired training windows. Score splits have no entry in this collector."""
from common import ROOT, RECEIPT, solid, SEEDS, timed, runtime, write, save, sha, cat
from pathlib import Path
import sys,time,torch


@torch.no_grad()
def gather(mode):
    plan={"pilot":(3,[(8,"base"),(16,"base"),(32,"base"),(32,"base"),(32,"base")]),
          "fit":(40,[(32,"noise" if j%5==4 else "base") for j in range(40)]),
          "cal":(8,[(32,"base") for _ in range(8)])}
    if mode not in plan:
        raise ValueError(mode)
    out=RECEIPT if mode=="pilot" else ROOT/"private"/f"motion-{mode}"
    if out!=RECEIPT:
        out.mkdir()
    with timed("runtime"):
        apps={101:runtime()}
        from motion_data import recorded,innovations,labels
    meta=[]
    for j,(n,panel) in enumerate(plan[mode][1]):
        start=j*32
        seed=SEEDS[j%8] if mode!="pilot" else 101
        if seed not in apps:
            apps[seed]=runtime(seed)
        app=apps[seed]
        begin=time.monotonic()
        with timed("acquisition",n*8,panel=panel,start=start):
            m,rig,p,survey,times,y,images=recorded(app,mode,panel,start,n)
        with timed("dry",n*8,panel=panel,start=start):
            pr,post,nominal,z=innovations(app,m,rig,p,survey,images)
            record=labels(m,pr,nominal,z,times,y)
            assert all(v.isfinite().all() for v in record.values())
        with timed("cache",n*8,panel=panel,start=start):
            f=out/f"part_{j:03d}.pt"
            with f.open("xb") as w:
                torch.save({k:v.cpu() for k,v in record.items()},w)
            meta.append(dict(name=f.name,sha=sha(f),batch=n*8,n=n,start=start,panel=panel,seed=seed,
                             seconds=time.monotonic()-begin,bytes=f.stat().st_size,shape=list(z.shape)))
        print("GATHER21",mode,j,meta[-1],flush=True)
        del y,images,nominal,z,record,pr,post
    write(out/"manifest.json",dict(split=mode,source=str(RECEIPT),items=meta))


if __name__=="__main__":
    gather(sys.argv[1])
