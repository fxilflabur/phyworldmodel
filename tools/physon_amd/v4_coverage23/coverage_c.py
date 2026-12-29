"""Benchmarks and independent evaluation of material coverage, with static and dynamic gates."""
import sys,datetime as dt,time,math
import torch,numpy as np
from materials_c import WORK,VERSION,BASE,HERE_C,ARMS,N,EPOCHS,SPACE,network,evaluate_input,SEEDS
from common import runtime,solid,timed,sha,ROOT,RECEIPT,write,read,save,load
from glass22 import source

TRIALS=("original",*ARMS)


@torch.no_grad()
def diagnostic(which):
    app=runtime()
    from simulate_c import paired,measure,factor_grid,FACTORS
    src=source()
    if which=="pilot":
        with timed("hybrids",128):
            table=factor_grid(app,src)
            results={k:v.tolist() for k,v in table.items()}
            ref=load(ROOT/"records/topology/matched.npz")
            check=np.array_equal(table["new"][0],ref["new"][0,:,:2]) and np.array_equal(table["new"][-1],ref["new"][8,:,:2])
            results.update(exact_total_replay=bool(check),factors=list(FACTORS))
            print("FACTOR",check,table["new"][[0,-1]].tolist())
            write(RECEIPT/"factor.json",results)
            assert check
        for j,n in enumerate((8,16,32,32,32)):
            with timed("trajectory_bench",2*n,batch=2*n,j=j):
                x,h=evaluate_input("pilot",32*j,n)
                r=paired(app,src,x,h,solid(app),True)
                z=paired(app,src,x,h,solid(app))
                q=measure(z,r)
                print("COVERAGE_BENCH",j,float(q["position"].mean()),flush=True)
    elif which=="check":
        stats={}
        for s in SEEDS:
            if s!=101:
                app=runtime(s)
            with timed("public_skywalk",8,seed=s):
                x=np.repeat(src["materials"],2,0)
                h=np.array([float(src["x"][0,245:,2].mean()),5.5])
                stats[s]={}
                for name in ARMS:
                    net=network(app,name)
                    y=paired(app,src,x,h,net,False,600)
                    stats[s][name]={k:v.reshape(2,2).tolist() for k,v in y.items() if k in ("new","exterior","hit","impulse")}
                    stats[s][name]["error"]=y["mare"][0].tolist()
                print("PUBLIC",s,stats[s]["narrow"]["new"],stats[s]["broad"]["new"],flush=True)
        write(RECEIPT/"diagnostic.json",stats)
    else:
        raise ValueError(which)


def value():
    files=read(HERE_C/"manifest.json")
    for name,h in files.items():
        assert sha(HERE_C/name)==h
    weights={}
    for job in ("c_pilot","c_bench","c_fit","c_check"):
        assert (ROOT/"records"/job/"rc").read_text().strip()=="0"
    for seed in SEEDS:
        for arm in ARMS:
            path=WORK/f"{arm}_{seed}.pt"
            weights[path.name]=sha(path)
            assert read(ROOT/"records/c_fit"/f"{arm}_{seed}.json")["sha"]==weights[path.name]
    return dict(schema="coverage-23",seed_space=SPACE,train=N,epochs=EPOCHS,seeds=list(SEEDS),
        source=sha(HERE_C/"manifest.json"),base=VERSION,files=files,weights=weights,
        mask_source=sha(ROOT/"records/unload_long/glass1.npz"),batch=32,steps=420,
        panels={"cross":128,"base":128},bootstrap=50000,arms=list(TRIALS))


def freeze():
    meta=value()
    meta["created"]=dt.datetime.now(dt.timezone.utc).isoformat()
    write(WORK/"lock.json",meta)
    print("LOCK",sha(WORK/"lock.json"),flush=True)


@torch.no_grad()
def score(digest,resume=False):
    assert sha(WORK/"lock.json")==digest
    meta=read(WORK/"lock.json")
    meta.pop("created")
    assert meta==value()
    result=WORK/"scores"
    result.mkdir(exist_ok=resume)
    with timed("models"):
        apps={s:runtime(s) for s in SEEDS}
        from simulate_c import paired,measure
        models={s:{a:network(apps[s],a,meta["weights"]) for a in TRIALS} for s in SEEDS}
        src=source()
    rows=[]
    for group,n in meta["panels"].items():
        for start in range(0,n,32):
            name=f"{group}_{start:04d}"
            f=result/(name+".npz")
            receipt=result/(name+".json")
            if resume and receipt.exists():
                row=read(receipt)
                assert row["lock"]==digest and row["sha"]==sha(f)
                rows.append(row)
                continue
            t=time.monotonic()
            with timed("reference",64,start=start,panel=group):
                x,h=evaluate_input(group,start,32)
                ref=paired(apps[101],src,x,h,models[101]["original"],True)
            details=[]
            with timed("paired",64*3*len(SEEDS),panel=group,start=start):
                for s in SEEDS:
                    metrics={}
                    for arm in TRIALS:
                        y=paired(apps[s],src,x,h,models[s][arm])
                        q=measure(y,ref)
                        assert all(v.shape==(32,2) and np.isfinite(v).all() for v in q.values())
                        metrics.update({arm+"_"+k:v for k,v in q.items()})
                        del y
                    details.append(metrics)
                del ref
            save(f,{k:np.stack([a[k] for a in details]) for k in details[0]})
            info=dict(name=name,lock=digest,sha=sha(f),columns=sorted(details[0]),start=start,families=32,
                      panel=group,seeds=list(SEEDS),elapsed=time.monotonic()-t)
            write(receipt,info)
            rows.append(info)
            print("SHARD",name,info["sha"],info["elapsed"],flush=True)
    write(result/"index.json",dict(lock=digest,track="coverage",items=rows))


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="seal":
        freeze()
    elif mode=="score":
        score(sys.argv[2],"--resume" in sys.argv[3:])
    else:
        diagnostic(mode)
