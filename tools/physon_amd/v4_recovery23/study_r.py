"""Lock post-impact inference separately from primary test metrics."""
import datetime as dt,sys,time,torch,numpy as np
from frozen import WORK,ROOT,RECEIPT,SEEDS,PRIOR,HERE_R,runtime,numpy,sha,read,write,timed,save
from tune_r import load_model

PLAN=dict(base=128,long=128,joint=64,blank=32,notch=128)
FIRST="b5557a9a1fab6526526429ae9f450dd948bc74ecd1c9c9b864542a3928627db4"


def info():
    assert sha(ROOT/"private/test/lock.json")==FIRST
    sources=read(HERE_R/"manifest.json")
    for f,h in sources.items():
        assert sha(HERE_R/f)==h
    assert set(sources)=={p.name for p in HERE_R.iterdir() if p.is_file() and p.name!="manifest.json"}
    for job in ("r_pilot","r_input","r_bench","r_train","r_tune","r_smoke_b"):
        assert (ROOT/"records"/job/"rc").read_text().strip()=="0"
    parameters=read(ROOT/"records/r_tune/chosen.json")
    weights={}
    for seed in SEEDS:
        f=WORK/f"recovery_{seed}.pt"
        weights[f.name]=sha(f)
        assert weights[f.name]==read(ROOT/"records/r_train"/f"fit_{seed}.json")["sha"]
    return dict(schema="ft22r-23r",source=sha(HERE_R/"manifest.json"),files=sources,base=PRIOR,
         trial=FIRST,weights=weights,settings=parameters["option"],choice=sha(ROOT/"records/r_tune/chosen.json"),
         fit=sha(WORK/"fit/manifest.json"),dev=sha(WORK/"dev/manifest.json"),seeds=list(SEEDS),panels=PLAN,
         batch=32,group="independent",space=2026122924,bootstrap=50000)


def freeze():
    meta=info()
    meta["created"]=dt.datetime.now(dt.timezone.utc).isoformat()
    write(WORK/"lock.json",meta)
    print("LOCK",sha(WORK/"lock.json"),flush=True)


@torch.no_grad()
def score(digest,resume):
    frozen=read(WORK/"lock.json")
    assert sha(WORK/"lock.json")==digest
    frozen.pop("created")
    assert frozen==info()
    dest=WORK/"independent"
    dest.mkdir(exist_ok=resume)
    with timed("recovery_load"):
        apps={s:runtime(s) for s in SEEDS}
        from weights import trained
        from recover_r import shared_input,experiment,timeline
        models={s:load_model(s,frozen["weights"]) for s in SEEDS}
        clocks={s:trained("breaks",s,read(ROOT/"private/test/lock.json")["weights"]) for s in SEEDS}
    rows=[]
    for panel,count in PLAN.items():
        for start in range(0,count,32):
            name=f"{panel}_{start:04d}"
            receipt=dest/(name+".json")
            f=dest/(name+".npz")
            if resume and receipt.exists():
                row=read(receipt)
                assert row["lock"]==digest and row["sha"]==sha(f) and row["name"]==name
                rows.append(row)
                continue
            begin=time.monotonic()
            with timed("new_observations",64,panel=panel,start=start):
                shared=shared_input(apps[101],"independent",panel,start,32)
            data,meta=[],[]
            with timed("new_predictions",64*len(SEEDS),panel=panel,start=start):
                for s in SEEDS:
                    args=(apps[s],models[s],frozen["settings"])
                    if panel=="notch":
                        z,checks=timeline(*args,clocks[s],shared)
                    else:
                        z,checks,_=experiment(*args,shared)
                    assert checks["max_residual"]<=2.e-5
                    assert all(v.shape==(64,) and np.isfinite(v).all() for v in z.values())
                    data.append(z)
                    meta.append(dict(seed=s,**checks))
                del shared
            output={k:np.stack([v[k] for v in data]) for k in data[0]}
            save(f,output)
            row=dict(lock=digest,name=name,track="recovery",split="independent",panel=panel,start=start,
                     families=32,seeds=list(SEEDS),sha=sha(f),columns=sorted(output),info=meta,
                     elapsed=time.monotonic()-begin)
            write(receipt,row)
            rows.append(row)
            print("SHARD recovery",panel,start,row["sha"],row["elapsed"],flush=True)
    write(dest/"index.json",dict(track="recovery",split="independent",lock=digest,items=rows))


if __name__=="__main__":
    if sys.argv[1]=="seal":
        freeze()
    elif sys.argv[1]=="score":
        score(sys.argv[2],"--resume" in sys.argv[3:])
    else:
        raise SystemExit("Choose seal or score")
