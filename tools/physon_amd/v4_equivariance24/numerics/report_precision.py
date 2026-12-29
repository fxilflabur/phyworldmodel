"""Material summation follow-up. Crossing over implementations is distinct from a rename test."""
from pathlib import Path
import sys,gzip,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import analyze24 as a
from transfer.report_transfer import export
from statistics23 import draw_weights,roundjson
import numpy as np

DEST=a.EVIDENCE/"precision"
LOCK="bf64efa24ec39f441c2b7b3e1675ab7159a93fff8801c439dd9f6ef00045a9a0"
PANELS=dict(trio=512,long=512,base=64,cross=64,tie=64,five=64,more=64)


def config():
    assert a.sha(DEST/"lock.json")==LOCK
    meta=a.get(DEST/"lock.json")
    assert meta["pins"]==a.get(a.EVIDENCE/"transfer/lock.json")["pins"]
    payload=(json.dumps(meta["files"],sort_keys=True,indent=2)+"\n").encode()
    assert hashlib.sha256(payload).hexdigest()==meta["source"]
    assert meta["statistic"]==[50000,.975,247104] and meta["seeds"]==[101,102,103,104]
    for k,v in meta["files"].items():
        if k=="joint24.py": p=a.HERE/"transfer/tasks24.py"
        elif k.endswith(".md"): p=a.ROOT/"docs"/k
        elif k in ("tasks24.py","sums24.py"): p=a.HERE/"numerics"/k
        else: p=a.HERE/k
        assert a.sha(p)==v,p
    assert sorted((r["mode"],r["offset"]) for r in meta["tasks"])==sorted((k,30000+i) for k,n in PANELS.items() for i in range(0,n,64))
    return meta


def fields(path,n):
    with gzip.open(path,"rt",encoding="ascii") as f:
        names=next(f).strip().split(",")
        x=np.loadtxt(f,delimiter=",")
    assert x.shape==(n*8,len(names)) and np.isfinite(x).all()
    assert len(names)==len(set(names)) and names[:3]==["seed","family","twin"]
    i=np.arange(8*n)
    assert np.array_equal(x[:,:3],np.stack((101+i//(2*n),i//2%n,i%2),1))
    return {k:v.reshape(4,n,2) for k,v in zip(names[3:],x[:,3:].T,strict=True)}


def evaluate(name,n,source):
    path=DEST/(name+".csv.gz")
    if source:
        parts=[]
        for pos in range(30000,30000+n,64):
            with np.load(source/f"{name}_{pos:05d}.npz",allow_pickle=False) as z:
                parts.append({k:z[k].astype(np.float64) for k in z.files})
                assert all(r.shape==(4,128) for r in parts[-1].values())
        full={k:np.concatenate([v[k] for v in parts],1).reshape(4,n,2) for k in parts[0]}
        export(path,full,n)
    d=fields(path,n)
    if source: assert all(np.array_equal(full[k],v) for k,v in d.items())
    flags={}
    rows={}
    assert np.array_equal(d["original_new_ref"],d["stable_new_ref"])
    for variant in ("original","stable"):
        for k in ("mass","center","linear","angular","kinetic"):
            assert np.max(abs(d[variant+"_"+k]))<=2.e-6
        u=lambda k:d[variant+"_"+k]
        assert (u("time_match")<=np.minimum(u("new"),u("new_ref"))).all()
    checks=["prob","gap","hard"]+[pos+"_"+k for pos in ("coarse","switch","loaded","free") for k in ("x","v","first")]
    for g in ("original_perm","stable_perm","across"):
        diff=np.zeros((4,n,2),bool)
        any_change=diff.copy()
        details={}
        for k in checks:
            x=d[g+"_"+k]
            lim=2.e-6 if k in ("prob","gap") else (1.e-5 if k.endswith(("_x","_v")) else 0.)
            assert np.all(x>=0.)
            any_change|=x>0.
            diff|=x>lim
            details[k]=dict(peak=float(x.max()),nonzero=int((x>0).sum()),over_limit=int((x>lim).sum()))
        if g!="across":
            flags[g]=not diff.any()
        rows[g]=dict(changed=int(any_change.sum()),above_envelope=int(diff.sum()),checks=details)
    m=np.stack([d[k+"_position"].mean(2) for k in ("stable","original")],2)
    m0=m.mean((0,1))
    delta=m[:,:,0]-m[:,:,1]
    rng=np.random.default_rng([247104,int(hashlib.sha256(name.encode()).hexdigest()[:8],16)])
    draws=[]
    for _ in range(50):
        seeds=draw_weights(rng,1000,4)
        families=draw_weights(rng,1000,n)
        avg=((families@m.transpose(1,0,2).reshape(n,8)).reshape(1000,4,2)*seeds[:,:,None]).sum(1)
        draws.append(avg[:,0]/avg[:,1]-1)
    lo,hi=np.quantile(np.concatenate(draws),[.0125,.9875])
    if name in ("trio","long"):
        flags["accuracy"]=bool(hi<=.01)
    return roundjson(dict(families=n,paired=8*n,comparisons=rows,gates=flags,
        cost=dict(value=m0[0]/m0[1]-1,lo=lo,hi=hi,changed_pairs=int((delta!=0).sum())),
        mean={k:v.mean() for k,v in d.items() if not k.startswith(("across","original_perm","stable_perm"))}))


def run(source=None):
    config()
    result={k:evaluate(k,n,source) for k,n in PANELS.items()}
    for k,q in result.items():
        print(k,q["gates"],[r["changed"] for r in q["comparisons"].values()],q["cost"],flush=True)
    out=DEST/"summary.json"
    if source: a.put(out,result)
    else: a.assert_close(result,a.get(out))
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--import-from",type=Path)
    run(p.parse_args().import_from)
