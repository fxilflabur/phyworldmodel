"""Independent evaluation of the FT21S frozen sensor policy."""
import datetime as dt
import sys,time,torch,numpy as np
from parent_s import VERSION,PRIMARY,SOURCE,WORK,ROOT,RECEIPT,runtime,SEEDS,sha,write,read,timed,save

PLAN=dict(base=64,noise=128,glitch=128,random=64,occluded=64,ood=64)


def manifest():
    assert sha(ROOT/"private/test/lock.json")==PRIMARY
    for job in ("s_smoke_b","s_pilot","s_input","s_bench","s_fit","s_tune"):
        assert (ROOT/"records"/job/"rc").read_text().strip()=="0",job
    sources=read(SOURCE/"manifest.json")
    for f,h in sources.items():
        assert sha(SOURCE/f)==h
    assert set(sources)=={k.name for k in SOURCE.iterdir() if k.is_file() and k.name!="manifest.json"}
    params=read(ROOT/"records/s_tune/policy.json")
    weights={}
    for seed in SEEDS:
        path=WORK/f"noise_{seed}.pt"
        weights[path.name]=sha(path)
        assert read(ROOT/"records/s_fit"/f"fit_{seed}.json")["sha"]==weights[path.name]
    return dict(schema="ft21s",base=VERSION,trial=PRIMARY,space=2026122925,split="verify",panels=PLAN,
        batch=32,bootstrap=50000,seeds=list(SEEDS),weights=weights,files=sources,
        source=sha(SOURCE/"manifest.json"),choice=sha(ROOT/"records/s_tune/policy.json"),
        cache={k:sha(WORK/k/"manifest.json") for k in ("train","dev","calibrate")},
        settings={k:params[k] for k in ("gain","option","guard")})


def seal():
    meta=manifest()
    meta["created"]=dt.datetime.now(dt.timezone.utc).isoformat()
    write(WORK/"lock.json",meta)
    print("LOCK",sha(WORK/"lock.json"),flush=True)


@torch.no_grad()
def score(digest,resume):
    assert sha(WORK/"lock.json")==digest
    meta=read(WORK/"lock.json")
    meta.pop("created")
    assert meta==manifest()
    path=WORK/"verify"
    path.mkdir(exist_ok=resume)
    with timed("load"):
        apps={s:runtime(s) for s in SEEDS}
        from learn_s import adapted
        from compare_s import evaluate
        from sense_s import capture
        from weights import trained
        old={s:trained("repeat",s,read(ROOT/"private/test/lock.json")["weights"]) for s in SEEDS}
        new={s:adapted(s,meta["weights"]) for s in SEEDS}
    records=[]
    for name,n in PLAN.items():
        for j in range(0,n,32):
            label=f"{name}_{j:04d}"
            receipt=path/(label+".json")
            f=path/(label+".npz")
            if resume and receipt.exists():
                item=read(receipt)
                assert item["lock"]==digest and item["name"]==label and sha(f)==item["sha"]
                records.append(item)
                continue
            start=time.monotonic()
            with timed("optics",256,panel=name,start=j):
                given=capture(apps[101],"verify",name,j,32)
            data,audits=[],[]
            with timed("paired",256*len(SEEDS),panel=name,start=j):
                for s in SEEDS:
                    d,info=evaluate(apps[s],old[s],new[s],meta["settings"],given)
                    assert info["max_residual"]<=2.e-5
                    assert all(v.shape==(64,4) and np.isfinite(v).all() for v in d.values())
                    data.append(d)
                    audits.append(dict(seed=s,**info))
                del given
            arrays={k:np.stack([d[k] for d in data]) for k in data[0]}
            save(f,arrays)
            item=dict(lock=digest,name=label,track="robust",split="verify",panel=name,start=j,
                     families=32,seeds=list(SEEDS),sha=sha(f),columns=sorted(arrays),info=audits,
                     elapsed=time.monotonic()-start)
            write(receipt,item)
            records.append(item)
            print("SHARD robust",name,j,item["sha"],item["elapsed"],flush=True)
    write(path/"index.json",dict(track="robust",split="verify",lock=digest,items=records))


if __name__=="__main__":
    if sys.argv[1]=="seal":
        seal()
    elif sys.argv[1]=="score":
        score(sys.argv[2],"--resume" in sys.argv[3:])
    else:
        raise SystemExit("Choose seal or score")
