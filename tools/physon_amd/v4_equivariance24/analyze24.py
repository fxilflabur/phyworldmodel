"""NumPy-only analysis of the registered first and subsequent panels. No simulation or model weights."""
import os,sys,gzip,io,csv,json,hashlib
for env in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env]="1"
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
EVIDENCE=ROOT/"results/amd_v04_equivariance24"
sys.path.insert(0,str(HERE.parent/"v4_analysis23"))
import statistics23 as bootstrap
from statistics23 import Paired,improvement,roundjson,f1
bootstrap.SEED=6242601
PINS={"primary":"a4d55d952b934c441c70199a75089fb73b2ec11f8416b41b317651d880bfe317","revision":"73f249758e5bec722b921ed8ecc205717c17fe9596c80d10348daa8f4fd807fb"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def put(path,values):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(values,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8",newline="\n")


def bundle(key):
    f=EVIDENCE/(key+".json")
    assert sha(f)==PINS[key]
    return get(f)


def validate(key,panel,data):
    n=bundle(key)["plan"][panel]
    assert all(v.shape==(8,n,2) and np.isfinite(v).all() for v in data.values())
    variants=[k.removesuffix("_location") for k in data if k.endswith("_location")]
    assert ("set" in variants and ("refined" in variants)==(key=="revision"))
    for name in variants:
        getcol=lambda v:data[name+"_"+v]
        assert (getcol("matched")<=np.minimum(getcol("actual"),getcol("predicted"))).all()
        assert (getcol("timed")<=getcol("matched")).all()
        assert (getcol("actual")==data["set_actual"][:1]).all()
        assert (getcol("gap_true")==data["set_gap_true"][:1]).all()
        assert (getcol("gap_match")<=np.minimum(getcol("gap_true"),getcol("gap_pred"))).all()
        if name+"_total_leak" in data:
            assert np.allclose(getcol("total_leak"),sum(getcol(k) for k in ("old_leak","early_leak","late_leak")),rtol=1.e-10,atol=1.e-9)
    if key=="primary":
        for arm in ("uniform","exchange","shell"):
            for k in ("brier","gap_match","gap_pred"):
                assert np.array_equal(data["set_"+k],data[arm+"_"+k])
        if panel in ("none","twins","one"):
            assert np.allclose(data["uniform_location"],data["set_location"],atol=1.e-6)
    elif panel=="none":
        assert np.array_equal(data["set_location"],data["refined_location"])


def table(key,panel):
    return EVIDENCE/"tables"/f"{key}-{panel}.csv.gz"


def fetch(key,panel):
    path=table(key,panel)
    with gzip.open(path,"rt",encoding="ascii") as f:
        names=next(f).strip().split(",")
        x=np.loadtxt(f,delimiter=",",dtype=np.float64)
    n=bundle(key)["plan"][panel]
    assert x.shape==(16*n,len(names)) and names[:3]==["seed","family","twin"]
    i=np.arange(16*n)
    assert ((101+i//(n*2))==x[:,0]).all() and ((i//2)%n==x[:,1]).all() and (i%2==x[:,2]).all()
    data={k:r.reshape(8,n,2) for k,r in zip(names[3:],x[:,3:].T,strict=True)}
    assert len(data)==len(names)-3
    validate(key,panel,data)
    return data


def export(key,panel,d):
    path=table(key,panel)
    path.parent.mkdir(parents=True,exist_ok=True)
    names=sorted(d)
    vals=np.stack([d[k] for k in names],-1)
    n=vals.shape[1]
    with path.open("wb") as fp,gzip.GzipFile(fileobj=fp,filename="",mode="wb",compresslevel=7,mtime=0) as z,io.TextIOWrapper(z,encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["seed","family","twin",*names])
        for i,row in enumerate(vals.reshape(-1,len(names))):
            w.writerow([101+i//(n*2),(i//2)%n,i%2,*[int(q) if q.is_integer() else q for q in row]])
    reloaded=fetch(key,panel)
    assert all(np.array_equal(reloaded[k],d[k]) for k in d)


def ingest(key,source):
    meta=bundle(key)
    index=get(source/"index.json")
    assert index["lock"]==PINS[key] and len(index["rows"])==sum(meta["plan"].values())//32
    for panel,n in meta["plan"].items():
        keep=[]
        for row in sorted([v for v in index["rows"] if v["panel"]==panel],key=lambda u:u["start"]):
            verify_row(key,row)
            assert row["start"]==len(keep)*32
            path=source/row["name"]
            assert sha(path)==row["sha"]
            with np.load(path,allow_pickle=False) as f:
                assert sorted(f.files)==row["columns"]
                arrays={k:f[k].astype(float) for k in f.files}
                assert all(x.shape==(8,64) for x in arrays.values())
                keep.append(arrays)
        d={k:np.concatenate([q[k] for q in keep],1).reshape(8,n,2) for k in keep[0]}
        validate(key,panel,d)
        export(key,panel,d)
        print("COLLECT",key,panel,n,len(d),flush=True)
    put(EVIDENCE/f"{key}-sources.json",index)


def verify_row(key,row):
    assert row["stage"]==bundle(key)["stage"]
    assert row["seeds"]==list(range(101,109)) and row["n"]==32
    assert row["lock"]==PINS[key] and row["name"]==row["panel"]+f'_{row["start"]:04d}.npz'
    assert [v["seed"] for v in row["info"]]==row["seeds"]
    assert all(v["residual"]<=2.e-5 and v["continuations"]==1 for v in row["info"])


def equivalence(data):
    limits=dict(prob_delta=2.e-6,gap_delta=2.e-6,assignment=0,x_delta=1.e-5,force_delta=1.e-4,
                broken_delta=0,resume_x=1.e-5,resume_first=0)
    columns=[*limits,"v_delta","hit_delta","energy_delta"]
    if "optical_delta" in data: columns.append("optical_delta")
    peaks={k:float(data[k].max()) for k in columns}
    drift={k:int((data[k]>0).sum()) for k in columns}
    violations=sum(int((data[k]>a).sum()) for k,a in limits.items())
    return dict(peaks=peaks,nonzero=drift,violations=violations,checked=int(data["x_delta"].size))


def analyze(key,panel):
    d=fetch(key,panel)
    stat=Paired(d,f"ft24.{key}.{panel}")
    name="refined" if key=="revision" else "set"
    peers=[k[:-9] for k in d if k.endswith("_location") and k!=name+"_location"]
    for p in [name,*peers]:
        assert p+"_mix" in d
    fields=["location","mix","brier","tv","physical_mse","hardness","toughness","final","speed","impulse",
            "gap_pred","gap_match","gap_true","matched","timed","actual","predicted"]
    keys=[p+"_"+f for p in [name,*peers] for f in fields]
    support=["total_leak","late_leak","support"]
    keys.extend([p+"_"+f for p in [name,*peers] for f in support if p+"_"+f in d])
    def compare(x):
        ans={}
        for arm in [name,*peers]:
            c=lambda field:x[arm+"_"+field]
            ans[arm+"_time_f1"]=f1(c("timed"),c("predicted"),c("actual"))
            ans[arm+"_break_f1"]=f1(c("matched"),c("predicted"),c("actual"))
            ans[arm+"_gap_f1"]=f1(c("gap_match"),c("gap_pred"),c("gap_true"))
        for v in peers:
            for k in ("location","mix","brier","physical_mse","hardness","toughness","final","speed","impulse",*support):
                if v+"_"+k in x:
                    ans[v+"_"+k]=improvement(x[name+"_"+k],x[v+"_"+k])
            for k in ("time_f1","break_f1","gap_f1"):
                ans[v+"_gain_"+k]=ans[name+"_"+k]-ans[v+"_"+k]
        return ans
    stat.calculate(keys,compare)
    summary=stat.record()
    summary["symmetry"]=equivalence(d)
    summary["better"]={v:int(((stat.avg[v+"_location"]-stat.avg[name+"_location"]).mean(0)>1.e-12).sum()) for v in peers}
    gates={}
    if key=="primary":
        if panel in ("trio","long"):
            min_gain=.15 if panel=="trio" else .10
            gates["useful"]=all(stat.positive(s,min_gain) for s in ("uniform_location","uniform_mix")) and stat.positive("exchange_location",0.)
        if panel=="tie":
            gates["tie"]=stat.positive("sorted_location",.10) and stat.positive("sorted_mix",.20)
    else:
        if panel in ("trio","long"):
            gates["value_of_residual"]=stat.positive("control_location",.05) and stat.rows["set_location"]["value"]>=-.02
    if panel in ("base","cross"):
        # Improvement is 1 - candidate/baseline. Its lower bound controls the upper cost bound.
        gates["replacement"]=all(stat.rows["sorted_"+v]["lo"]>=-e for v,e in (("location",.10),("mix",.15),("brier",.10)))
    summary["gates"]=gates
    return roundjson(summary)


def assert_close(q,r):
    if isinstance(q,dict):
        assert set(q)==set(r)
        for k in q: assert_close(q[k],r[k])
    elif isinstance(q,(list,float)):
        assert np.allclose(q,r,rtol=1.e-8,atol=3.e-10)
    else: assert q==r


def run(key,check=False):
    meta=bundle(key)
    index=get(EVIDENCE/f"{key}-sources.json")
    assert index["lock"]==PINS[key]
    assert {v["name"] for v in index["rows"]}=={f"{k}_{j:04d}.npz" for k,n in meta["plan"].items() for j in range(0,n,32)}
    assert len(index["rows"])==sum(meta["plan"].values())//32
    for v in index["rows"]: verify_row(key,v)
    summary={}
    for p in sorted(meta["plan"]):
        z=analyze(key,p)
        summary[p]=z
        print(p,z["gates"],"violations",z["symmetry"]["violations"],"location",round(z["mean"]["set_location"],6),
              {k:round(v["value"],4) for k,v in z["paired"].items() if k in ("uniform_mix","uniform_location","sorted_mix","sorted_location","control_location","set_location")},flush=True)
    f=EVIDENCE/f"{key}-summary.json"
    if check: assert_close(summary,get(f))
    else: put(f,summary)
    return summary


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("primary","revision"))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.input: ingest(args.stage,args.input)
    run(args.stage,args.check)
