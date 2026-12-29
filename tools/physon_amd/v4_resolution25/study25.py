"""Close the plan before generating any scoring samples. No metaparameters in workers."""
import sys
import datetime
import json
import platform
from pathlib import Path

import torch
import numpy as np
from common import (ROOT, HERE, RECEIPT, SEEDS, sha, read, write, save, timed, sync, runtime,
                    numpy, solid)
from gather25 import PARTS,name
from state25 import model, checkpoint

FAMILIES = 64
SIZES = {"test":{"base":256,"long":256,"joint":128,"mild":64},
         "repeat":{"base":256,"long":256}}
SEALED = ROOT/"private"/"sealed"
ARCHIVE_SHA = "a06a091eee188d0a2f4868df9ef6afbedfd9df2eaa3f1d7fa32d9c9b44f73707"
PARENT_SHA = "115599ef86cf5a1bdc0e092bc9abb8e1c3545e7c57a4260bdc5eefb445d80754"
BASE_REV = "50da52196fd2a86ef85351a7316efdd4f7d1d7ddb36536d74807534f80dec1ef"


def manifest(tune,qa):
    from common import PARENT
    assert sha(PARENT/"recheck.json")==PARENT_SHA and sha(PARENT/"revision20.py")==BASE_REV
    files = read(HERE/"sources.json")
    assert all(sha(HERE/n)==v for n,v in files.items())
    assert set(files)=={p.name for p in HERE.iterdir() if p.is_file() and p.name!="sources.json"}
    data = {}
    for split,count in PARTS.items():
        for i in range(count):
            key = name(split,i)
            meta = read(ROOT/"private"/"observed"/(key+".json"))
            assert meta["split"]==split and meta["key"]==key and meta["start"]==i*FAMILIES
            data[key]=meta["sha"]
    weights = {}
    for seed in SEEDS:
        folder = ROOT/"private"/"weights"
        record = read(folder/f"lift_{seed}.json")
        path = folder/f"lift_{seed}.pt"
        assert record["seed"]==seed and sha(path)==record["sha"]
        weights[seed] = record["sha"]
    for label in (tune,qa,"baseline1","learnbench","fit101","fit103","fit105","fit107"):
        assert (ROOT/"records"/label/"rc").read_text().strip()=="0"
    policy = read(ROOT/"records"/tune/"policy.json")
    checks = read(ROOT/"records"/qa/"qa.json")
    assert policy["seeds"] == list(SEEDS) and all(checks["equal"].values()) and checks["rejected"]
    return dict(version="FT25-1",panels=SIZES,policy=policy,qa=checks,stages=[tune,qa],
                dataset=data,training_specimens=4096,validation_specimens=512,weights=weights,
                parent_archive=ARCHIVE_SHA,parent_manifest=PARENT_SHA,base_rev=BASE_REV,
                sources=files,batch_families=FAMILIES,seeds=SEEDS,bootstrap=dict(seed=2026122925,draws=50000),
                software=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__))


def seal(tune,qa):
    package = manifest(tune,qa)
    SEALED.mkdir()
    package["created"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write(SEALED/"lock.json",package)
    print("LOCK",sha(SEALED/"lock.json"))


def check(digest):
    path = SEALED/"lock.json"
    if not digest or sha(path)!=digest:
        raise ValueError("sealed study must match the supplied hash")
    meta = read(path)
    del meta["created"]
    current = json.loads(json.dumps(manifest(*meta["stages"])))
    if meta!=current:
        raise ValueError("research configuration changed")
    return meta["policy"]["gain"]


def example(directory,key,g,w,ys):
    retain = dict(state_x=w.x,state_v=w.v,history=w.first,ids=w.m.original,
                  mass=w.mass,a=g.a,b=g.b,parent=g.parent,rest=g.rest,
                  source=np.array(g.old.bound),target=np.array(g.bound))
    for label,y in zip(("loaded","free"),ys):
        retain.update({label+"_"+k:y[k] for k in ("x","v","first","energy","jumps")})
    save(directory/(key+".npz"),retain)


@torch.no_grad()
def panel(split,kind,start,gain,models):
    from population25 import observe,oracle,from_start
    from predict25 import setup,alternatives,ARMS
    from score25 import actions,run,score
    scheme = split+"_"+kind+"_"+str(start)
    demo = split=="show"
    pilot = split=="pilot"
    units = 8 if demo else (32 if pilot and kind in ("base","long") else FAMILIES)
    folder = RECEIPT if (demo or pilot) else SEALED
    with timed("reference",2*units,key=scheme):
        m,g,p,d,rig,images = observe(models[0][0],split,kind,start,units)
        ctrl = actions(g,p)
        truth = from_start(g,p,oracle(d),None)
        reference = run(g,truth,ctrl)
        if demo:
            example(folder,"reference",g,truth,reference)
        del d
    metrics = {}
    residual = 0.
    for app,net in models:
        seed = app.seed
        with timed("inverse_prefix",2*units,seed=seed,key=scheme):
            est,w,short = setup(app,g,p,rig,images)
            if demo:
                save(folder/"input.npz",checkpoint(app,w,p,est,net,gain))
                save(folder/"coarse.npz",dict(x=torch.stack([w.frames[i][0] for i in range(0,81,4)],1),
                    first=w.first,a=m.a,b=m.b,ref=m.ref,source=np.array(m.bound)))
        with timed("alternatives",2*units,seed=seed,key=scheme,arms=len(ARMS)):
            seen = set()
            for arm,z,ledger in alternatives(g,p,est,w,short,net,gain):
                if arm in seen:
                    raise RuntimeError("duplicated arm")
                seen.add(arm)
                if arm!="E":
                    assert torch.equal(z.first,w.first[:,g.parent]) and torch.equal(z.live,w.live[:,g.parent])
                    assert torch.equal(z.x[:,g.bound:],w.x[:,m.bound:])
                results = run(g,z,ctrl)
                values,r = score(g,w,ledger,z,truth,results,reference)
                residual = max(r,residual)
                if demo:
                    example(folder,arm,g,z,results)
                if pilot or demo:
                    print("SCORED",arm,{k:float(v.double().mean()) for k,v in values.items()},flush=True)
                for k,v in values.items():
                    metrics.setdefault(arm+"_"+k,[]).append(v)
                del results
            assert seen==set(ARMS)
    with timed("export",2*units*len(models),key=scheme):
        data = {k:numpy(torch.stack(v)) for k,v in metrics.items()}
        info = dict(scheme=scheme,split=split,panel=kind,start=start,families=units,
                    seeds=[a.seed for a,_ in models],residual=residual,faults=0,
                    before=m.bound,after=g.bound,arms=ARMS)
        path = folder/(scheme+".npz")
        save(path,data)
        info["sha"] = sha(path)
        write(folder/(scheme+".json"),info)
        print("DONE",scheme,residual,{arm:float(data[arm+"_position"].mean()) for arm in ARMS},flush=True)


def main():
    cmd = sys.argv[1]
    if cmd=="seal":
        seal(*sys.argv[2:])
        return
    if cmd in ("pilot","show"):
        split,kind,start,stop,seeds = cmd,sys.argv[2],0,1,[101]
        gain = 1. if cmd=="pilot" else check(sys.argv[3])
    elif cmd=="score":
        _,_,digest,split,kind,s,e = sys.argv
        gain = check(digest)
        start,stop,seeds=int(s),int(e),SEEDS
        assert 0<=start<stop<=SIZES[split][kind] and start%FAMILIES==stop%FAMILIES==0
    else:
        raise ValueError("unknown command")
    with timed("load"):
        models = [(runtime(s),model(s,"cuda")) for s in seeds]
    for i in range(start,stop,FAMILIES):
        panel(split,kind,i,gain,models)


if __name__=="__main__":
    main()
