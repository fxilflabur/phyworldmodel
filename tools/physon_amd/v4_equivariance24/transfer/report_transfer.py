"""Recompute the disjoint joint test from compact per-family scores. Four seeds, no weight files."""
from pathlib import Path
import sys,csv,gzip,io,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import analyze24 as a
from statistics23 import draw_weights,improvement,f1,roundjson
import numpy as np

DEST=a.EVIDENCE/"transfer"
LOCK="5bf2389c3f27a88479fd20a53c60d81abbcd2a5ec13907ca5b862d6d83c2a282"
PANELS=dict(base=128,cross=128,trio=128,long=128,tie=64,five=64)


def config():
    assert a.sha(DEST/"lock.json")==LOCK
    meta=a.get(DEST/"lock.json")
    assert meta["pins"]==dict(a.PINS,multi=a.sha(a.ROOT/"results/amd_v04_resolution25/multi/lock.json"))
    payload=(a.json.dumps(meta["files"],sort_keys=True,indent=2)+"\n").encode()
    assert hashlib.sha256(payload).hexdigest()==meta["source"]
    assert meta["statistic"]==[50000,.975,6242526] and meta["seeds"]==[101,102,103,104]
    for k,v in meta["files"].items():
        p=(a.ROOT/"docs" if k.endswith(".md") else a.HERE/"transfer" if k=="tasks24.py" else a.HERE)/k
        assert a.sha(p)==v,p
    assert sorted((r["mode"],r["offset"]) for r in meta["tasks"])==sorted((k,i) for k,n in PANELS.items() for i in range(0,n,64))
    return meta


def export(path,d,n):
    fields=sorted(d)
    with path.open("wb") as fd,gzip.GzipFile(filename="",fileobj=fd,mode="wb",mtime=0,compresslevel=7) as z,io.TextIOWrapper(z,encoding="ascii",newline="") as fp:
        w=csv.writer(fp,lineterminator="\n")
        w.writerow(["seed","family","twin",*fields])
        for i,row in enumerate(np.stack([d[k] for k in fields],-1).reshape(8*n,-1)):
            w.writerow([101+i//(2*n),i//2%n,i%2,*[int(t) if t.is_integer() else t for t in row]])


def scores(mode,n,source):
    path=DEST/(mode+".csv.gz")
    if source:
        export(path,source,n)
    with gzip.open(path,"rt",encoding="ascii") as f:
        names=next(f).strip().split(",")
        x=np.loadtxt(f,delimiter=",")
    assert x.shape==(8*n,len(names)) and len(set(names))==len(names) and names[:3]==["seed","family","twin"]
    i=np.arange(8*n)
    assert np.array_equal(x[:,:3],np.stack((101+i//(2*n),i//2%n,i%2),1)) and np.isfinite(x).all()
    d={k:v.reshape(4,n,2) for k,v in zip(names[3:],x[:,3:].T,strict=True)}
    if source: assert all(np.array_equal(d[k],v) for k,v in source.items())
    return d


def measure(mode,d):
    arms=sorted(k[:-9] for k in d if k.endswith("_position"))
    assert arms==sorted(["SM","SE","RE","RM","RC"]+(["OM"] if mode in ("base","cross","tie") else []))
    for arm in arms:
        col=lambda q:d[arm+"_"+q]
        for k in ("old","new"):
            assert np.array_equal(col(k+"_ref"),d["RM_"+k+"_ref"])
            assert (col(k+"_match")<=np.minimum(col(k),col(k+"_ref"))).all()
        assert (col("time_match")<=col("new_match")).all()
    fields=("position","free","response","time_match","new_match","new","new_ref")
    keys=[arm+"_"+fld for arm in arms for fld in fields]
    def compute(u):
        out={}
        for arm in arms:
            s=lambda k:u[arm+"_"+k]
            out[arm+"_space_f1"]=f1(s("new_match"),s("new"),s("new_ref"))
            out[arm+"_time_f1"]=f1(s("time_match"),s("new"),s("new_ref"))
        for left,right in [("RM","SM"),("RM","RC"),("RE","SE")]+([("RM","OM")] if "OM" in arms else []):
            name=left+"_vs_"+right+"_"
            for fld in ("position","free","response"):
                out[name+fld]=improvement(u[left+"_"+fld],u[right+"_"+fld])
            out[name+"time_gain"]=out[left+"_time_f1"]-out[right+"_time_f1"]
        out["RM_over_RE"]=u["RM_position"]/u["RE_position"]
        return out
    vals=np.stack([d[k].mean(2) for k in keys],2)
    s,n,m=vals.shape
    def apply(v): return compute(dict(zip(keys,v.T)))
    seed=apply(vals.mean(1))
    avg=apply(vals.mean((0,1)))
    rng=np.random.default_rng([6242526,int(hashlib.sha256(mode.encode()).hexdigest()[:8],16)])
    draws={k:[] for k in avg}
    for _ in range(50):
        sw=draw_weights(rng,1000,s)
        fw=draw_weights(rng,1000,n)
        x=(fw@vals.transpose(1,0,2).reshape(n,-1)).reshape(1000,s,m)
        vals1=apply((x*sw[:,:,None]).sum(1))
        for k,v in vals1.items(): draws[k].append(v)
    paired={}
    for k,v in avg.items():
        lo,hi=np.quantile(np.concatenate(draws[k]),[.0125,.9875])
        paired[k]=dict(value=float(v),lo=lo,hi=hi,seeds=seed[k],positive=int((seed[k]>0).sum()))
    def passes(key,floor):
        q=paired[key]
        return q["value"]>=floor and q["lo"]>0 and q["positive"]>=3
    mask=np.zeros((s,n,2),bool)
    peaks={}
    for k,v in d.items():
        if k.startswith("rename_"):
            threshold=2.e-6 if k in ("rename_prob","rename_gap") else (1.e-5 if k.endswith(("_x","_v")) else 0.)
        elif k in {p+"_"+t for p in ("SM","RM","RC","OM") for t in ("mass","center","linear","angular","kinetic")}:
            threshold=2.e-6
        else:
            continue
        fail=np.abs(v)>threshold
        peaks[k]=dict(max=float(abs(v).max()),changed=int((v!=0).sum()),violate=int(fail.sum()))
        mask|=fail
    gates=dict(equivariant=not mask.any())
    if mode in ("trio","long"):
        gates.update(inverse_transfer=passes("RM_vs_SM_position",.02),stable_lift=passes("RM_vs_RC_position",.20))
    return roundjson(dict(families=n,seeds=s,affected=int(mask.sum()),peaks=peaks,gates=gates,paired=paired,
                          mean={k:np.mean(v) for k,v in d.items()}))


def run(source=None):
    meta=config()
    result={}
    for mode,n in PANELS.items():
        raw=None
        if source:
            parts=[]
            for i in range(0,n,64):
                with np.load(source/f"{mode}_{i:04d}.npz",allow_pickle=False) as z:
                    parts.append({k:z[k].astype(float) for k in z.files})
                    assert all(v.shape==(4,128) for v in parts[-1].values())
            raw={k:np.concatenate([u[k] for u in parts],1).reshape(4,n,2) for k in parts[0]}
        data=scores(mode,n,raw)
        q=result[mode]=measure(mode,data)
        print(mode,q["gates"],q["affected"],*(q["paired"][k] for k in ("RM_vs_SM_position","RM_vs_RC_position")),flush=True)
    path=DEST/"summary.json"
    if source: a.put(path,result)
    else: a.assert_close(result,a.get(path))
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--import-from",type=Path)
    run(p.parse_args().import_from)
