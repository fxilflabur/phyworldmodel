"""Prepare training-only batches of switch-state corrections."""
from pathlib import Path
import sys
import torch
from common import ROOT, RECEIPT, SEEDS, timed, runtime, sha, write, estimate, solid
from model25 import labelled

BATCH = 64
PARTS = {"fit":32, "dev":4}


def name(split, i):
    assert split in PARTS and i in range(PARTS[split])
    return f"{split}_{i:02d}"


def gather(split, start, stop):
    assert split in PARTS and 0<=start<stop<=PARTS[split]
    folder = ROOT/"private"/"observed"
    folder.mkdir(exist_ok=True)
    with timed("load"):
        apps = {s:runtime(s) for s in SEEDS}
        from population25 import observe, oracle, from_start
        from transfer25 import prefix
    for i in range(start,stop):
        key = name(split,i)
        seed = SEEDS[i % len(SEEDS)]
        app = apps[seed]
        with timed("prepare", BATCH*2, key=key):
            m, g, p, d, rig, images = observe(app,split,"base",i*BATCH,BATCH)
        with timed("inverse", BATCH*2, key=key):
            _, est = estimate(app,m,rig,p,images)
        with timed("prefix",BATCH*2,key=key):
            w, _ = prefix(m,p,est,solid(app))
            z = from_start(g,p,oracle(d),None)
        with timed("features",BATCH*2,key=key):
            batch = labelled(g,p,est,w,z)
            q = batch["target"]
            info = {group:t.abs().mean((0,1)).tolist() for group,t in
                    (("original",q[:,:m.bound]),("mid",q[:,m.bound:]))}
        with timed("to_cpu",BATCH*2,key=key):
            batch = {k:v.cpu() for k,v in batch.items()}
        with timed("save",BATCH*2,key=key):
            out = folder / f"{key}.pt"
            with out.open("xb") as f:
                torch.save(batch, f)
            meta = dict(seed=seed,start=i*BATCH,families=BATCH,split=split,panel="base",key=key,
                        sha=sha(out),bytes=out.stat().st_size,mean_absolute=info)
            write(folder / f"{key}.json",meta)
            print("GATHERED",meta,flush=True)
        del p,d,rig,images,est,w,z,q,batch


if __name__=="__main__":
    with torch.no_grad():
        gather(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
