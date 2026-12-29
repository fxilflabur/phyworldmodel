"""Freeze code, policy and weights before generation. Stream paired metrics one family batch at a time."""
import argparse,sys,time,platform,datetime as dt
from pathlib import Path
import torch, numpy as np
from common import runtime,read,write,save,sha,ROOT,HERE,RECEIPT,SEEDS,timed,sync
from weights import trained

N=32
PANELS={"events":{"base":256,"noise":64,"occluded":64,"glitch":64,"ood":64,"late":64,"blank":32},
        "world":{"base":256,"long":256,"joint":96,"mild":64},
        "breaks":{"long":256,"base":128,"joint":96}}
FILES={"events":"controls21/events.json","repeat":"controls_repeat/repeat.json","breaks":"controls23/breaks.json"}
TRAIN={"events":"train_events","repeat":"train_repeat","breaks":"train_breaks"}
PARENT_SHA="4204827432adf19c781546da206250fb2611a7be0a4acb7a3c9a642868a82846"
REV="f35a41bfe997121970f6c1913d7214c49906eaece11c0c72e018545cb14a9428"


def inventory():
    sources=read(HERE/"sources.json")
    for f,h in sources.items():
        assert sha(HERE/f)==h
    assert set(sources)=={p.name for p in HERE.iterdir() if p.is_file() and p.name!="sources.json"}
    weights={}
    files={}
    for track in TRAIN:
        for seed in SEEDS:
            filename=f"{track}_{seed}.pt"
            fit=ROOT/"records"/TRAIN[track]/f"fit_{seed}.json"
            meta=read(fit)
            assert meta["seed"]==seed and meta["track"]==track
            assert sha(ROOT/"private"/"weights"/filename)==meta["sha"]
            files[str(fit.relative_to(ROOT))]=sha(fit)
            weights[filename]=meta["sha"]
    for prefix in ("motion","repeat","hazard"):
        for split in ("fit","cal"):
            path=ROOT/"private"/f"{prefix}-{split}"/"manifest.json"
            files[str(path.relative_to(ROOT))]=sha(path)
    config={}
    for part,name in FILES.items():
        path=ROOT/"records"/name
        assert (path.parent/"rc").read_text().strip()=="0"
        files[str(path.relative_to(ROOT))]=sha(path)
        config[part]=read(path)
    return dict(schema="physon-transfer23-v1",parent=PARENT_SHA,revision=REV,config=config,weights=weights,files=files,
                panels=PANELS,batch=N,seeds=list(SEEDS),sources=sources,version=sha(HERE/"sources.json"),
                environment=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__),
                paired_bootstrap=dict(draws=50000,seed=2026122923,level=.975))


def seal(name):
    root=ROOT/"private"/name
    if name not in ("test","repeat"):
        raise ValueError(name)
    data=inventory()
    data.update(split=name,created=dt.datetime.now(dt.timezone.utc).isoformat())
    for track in ("controls21","controls_repeat","controls22","controls23","pilot23","restart22"):
        assert (ROOT/"records"/track/"rc").read_text().strip()=="0",track
    root.mkdir(exist_ok=False)
    write(root/"lock.json",data)
    print("LOCK",name,sha(root/"lock.json"))


def check(name,digest):
    path=ROOT/"private"/name/"lock.json"
    if not digest or sha(path)!=digest:
        raise RuntimeError("Provide the frozen lock digest")
    meta=read(path)
    assert meta["split"]==name
    expected=dict(meta)
    del expected["split"],expected["created"]
    assert expected==inventory()
    return meta


def controller(track,seed,meta):
    h=meta["weights"] if meta else None
    config=meta["config"] if meta else {k:read(ROOT/"records"/v) for k,v in FILES.items()}
    if track=="events":
        return (trained("repeat",seed,h),trained("events",seed,h),config["events"],config["repeat"])
    if track=="world":
        return ()
    if track=="breaks":
        return (trained("breaks",seed,h),config["breaks"]["option"])
    raise ValueError(track)


def get(track):
    if track=="events":
        from motion_data import recorded
        from recheck21 import experiment
        return lambda a,p,s,i,n:recorded(a,s,p,i,n),experiment
    if track=="world":
        from assess22 import acquire,experiment
    elif track=="breaks":
        from assess23 import acquire,experiment
    else:
        raise ValueError(track)
    return acquire,experiment


def paths(track,units,seeds):
    n=units*2
    # Reference and predictive continuations only. Three-axis surveys accounted separately.
    if track=="events":
        return dict(scenarios=4*n,reference=4*n,prediction=16*n*seeds,
                    physical_steps=4*n*(160+seeds*(160+160+160+96)))
    if track=="world":
        return dict(scenarios=n,reference=2*n,prediction=10*n*seeds,
                    physical_steps=n*(320+seeds*880))
    return dict(scenarios=n,reference=n,prediction=4*n*seeds,physical_steps=160*n*(1+4*seeds))


@torch.no_grad()
def run(track,split,digest=None,resume=False):
    pilot=split=="demo"
    meta=None if pilot else check(split,digest)
    root=RECEIPT/"demo" if pilot else ROOT/"private"/split/track
    root.mkdir(parents=True,exist_ok=resume)
    seeds=(101,104) if pilot else SEEDS
    with timed("models_"+track):
        apps={s:runtime(s) for s in seeds}
        args={s:controller(track,s,meta) for s in seeds}
        acquire,experiment=get(track)
    panels={k:N for k in ("base",{"events":"glitch","world":"long","breaks":"long"}[track])} if pilot else PANELS[track]
    results=[]
    for panel,total in panels.items():
        assert total%N==0
        for start in range(0,total,N):
            name=f"{panel}_{start:04d}"
            file=root/(name+".npz")
            receipt=root/(name+".json")
            if resume and receipt.is_file():
                item=read(receipt)
                if sha(file)!=item["sha"] or item["lock"]!=digest or item["name"]!=name:
                    raise RuntimeError("Invalid prior shard")
                results.append(item)
                continue
            t=time.monotonic()
            with timed("reference_"+track,2*N,panel=panel,start=start):
                shared=acquire(apps[101],panel,split,start,N)
            rows=[]
            details=[]
            with timed("predictions_"+track,2*N*len(seeds),panel=panel,start=start):
                for seed in seeds:
                    data,info,_=experiment(apps[seed],*args[seed],panel,split,start,N,shared=shared)
                    assert info["max_residual"]<=2.e-5
                    assert all(v.shape==((2*N,4) if track=="events" else (2*N,)) and np.isfinite(v).all() for v in data.values())
                    rows.append(data)
                    details.append(dict(seed=seed,**info))
                del shared
            with timed("write_"+track,2*N*len(seeds),panel=panel,start=start):
                arrays={k:np.stack([v[k] for v in rows]) for k in rows[0]}
                assert all(set(v)==set(arrays) for v in rows)
                save(file,arrays)
                item=dict(name=name,split=split,track=track,panel=panel,start=start,families=N,
                          seeds=list(seeds),sha=sha(file),columns=sorted(arrays),info=details,
                          lock=digest,receipt=RECEIPT.name,elapsed=time.monotonic()-t,
                          paths=paths(track,N,len(seeds)),assays=6*N,nominal=3*N*len(seeds))
                write(receipt,item)
                results.append(item)
            if pilot:
                if track=="world":
                    q=1.-arrays["keep_position"].mean()/arrays["heal_position"].mean()
                elif track=="events":
                    q=arrays["learned_second"][:,:,2].mean()-arrays["explicit_second"][:,:,2].mean()
                else:
                    f1=lambda k:2*arrays[k+"_tp"].sum()/(arrays[k+"_truth"]+arrays[k+"_pred"]).sum()
                    q=f1("timing")-f1("joint")
                print("DEMO",track,panel,q,flush=True)
            print("SHARD",track,panel,start,item["sha"],round(item["elapsed"],3),flush=True)
    write(root/"index.json",dict(track=track,split=split,lock=digest,items=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","demo","test","repeat"))
    p.add_argument("track",choices=(*PANELS,"test","repeat"))
    p.add_argument("digest",nargs="?")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.mode=="seal":
        seal(a.track)
    else:
        run(a.track,a.mode,a.digest,a.resume)
