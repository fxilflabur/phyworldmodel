"""Offline NumPy recomputation from the public, paired score tables (Python 3.10+)."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from stage25 import sources, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "results" / "amd_v04_resolution25"
LOCK = "8aeb8ecbb294d86eac1ebaa9967a4b7db7ebb3d604e675bb3b2d1302d1c243a3"
SEEDS = list(range(101,109))
ARMS = "ABCDEFGHI"
MAIN = ("test_base","test_long")
PANELS = ("test_base","test_long","test_joint","test_mild","repeat_base","repeat_long")
COUNTS = "old old_ref old_match new new_ref new_match time_match late early old_mid".split()
LEDGER = "mass center linear angular kinetic delta_k spring contact jump jump_max proxy proxy_signed".split()
COMMON = ("position last pre post velocity middle free response switch source energy "
          "free_energy switched_k source_k work input_k impulse").split()
CONSERVED = ("mass","center","linear","angular","kinetic")

if not __debug__:
    raise RuntimeError("validation requires assertions")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_test():
    assert sha(ROOT/"lock.json")==LOCK
    meta = read(ROOT/"lock.json")
    bodies = sources()
    assert set(bodies) == set(meta["sources"]) | {"sources.json"}
    assert all(digest(bodies[k])==h for k,h in meta["sources"].items())
    assert meta["seeds"]==SEEDS and meta["policy"]["gain"]==1.
    assert meta["policy"]["candidates"][np.argmin(np.mean(meta["policy"]["position"],axis=0))]==1.
    assert meta["bootstrap"]==dict(seed=2026122925,draws=50000)
    assert all(meta["qa"]["equal"].values()) and meta["qa"]["rejected"]
    assert len(meta["weights"])==8 and len(set(meta["weights"].values()))==8
    assert len(set(meta["dataset"].values()))==36
    assert meta["qa"]["static"]["guarded"]["drift"]<=1.e-4
    return meta


def write_table(path,arms,seed_ids,data):
    """One row per seed, family and twin. No hidden geometry, labels or event IDs."""
    fields = sorted(data)
    nseeds,nfamilies,twins = data[fields[0]].shape
    assert nseeds==len(seed_ids) and twins==2
    assert set(field.split("_",1)[0] for field in fields)==set(arms)
    with path.open("xb") as f, gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as target:
        target.write(("seed,family,twin,"+",".join(fields)+"\n").encode("ascii"))
        values = np.stack([data[k] for k in fields],axis=-1)
        for a,seed in enumerate(seed_ids):
            for family in range(nfamilies):
                for twin in range(2):
                    xs = values[a,family,twin]
                    row = f"{seed},{family},{twin},"+",".join(format(v,".12g") for v in xs)+"\n"
                    target.write(row.encode("ascii"))


def read_table(path,families,expect,seeds=SEEDS):
    assert path.is_file() and sha(path)==expect
    with gzip.open(path,"rt",encoding="ascii") as f:
        keys = f.readline().strip().split(",")
        raw = np.loadtxt(f,delimiter=",",dtype=np.float64)
    assert len(set(keys))==len(keys) and keys[:3]==["seed","family","twin"]
    assert raw.shape==(len(seeds)*families*2,len(keys)) and np.isfinite(raw).all()
    table = raw.reshape(len(seeds),families,2,-1)
    assert (table[...,0]==np.array(seeds)[:,None,None]).all()
    assert (table[...,1]==np.arange(families)[None,:,None]).all()
    assert (table[...,2]==np.arange(2)[None,None,:]).all()
    return {k:table[...,i] for i,k in enumerate(keys) if i>2}


def valid(data,arms=ARMS):
    expected = set()
    for arm in arms:
        measures = COMMON+COUNTS+([] if arm=="E" else LEDGER)
        expected.update(arm+"_"+m for m in measures)
        q = {k:data[arm+"_"+k] for k in measures}
        assert np.allclose(q["position"],.4*q["pre"]+.6*q["post"],atol=2.e-7)
        assert all((q[k]>=0).all() for k in COMMON if k!="input_k")
        assert all(((q[k]>=0)&(q[k]==np.floor(q[k]))).all() for k in COUNTS)
        assert (q["old_match"]<=np.minimum(q["old"],q["old_ref"])).all()
        assert (q["new_match"]<=np.minimum(q["new"],q["new_ref"])).all()
        assert (q["time_match"]+q["late"]+q["early"]==q["new_match"]).all()
        for k in ("old_ref","new_ref"):
            assert (q[k]==data[arms[0]+"_"+k][:1]).all()
        if arm=="E":
            continue
        assert np.allclose(q["kinetic"],abs(q["delta_k"])/np.maximum(1.,q["source_k"]),
                           rtol=2.e-6,atol=1.e-10)
        assert np.allclose(q["proxy"],abs(q["proxy_signed"])/np.maximum(1.,q["source_k"]),
                           rtol=2.e-6,atol=1.e-10)
        if arm in "ABCDFGHI":
            assert all((q[k]==data[arms[0]+"_"+k]).all() for k in ("old","old_match","old_mid"))
        if arm in "BCDFGHI":
            assert max(float(q[k].max()) for k in CONSERVED)<=2.e-6
    assert set(data)==expected


def ratios(q):
    def f1(a,b,m):
        denom = q[a]+q[b]
        return 2.*q[m]/max(denom,1.e-15)
    return dict(old_f1=f1("old","old_ref","old_match"),new_f1=f1("new","new_ref","new_match"),
                time_f1=f1("new","new_ref","time_match"))


def averages(data,arms=ARMS):
    out = {}
    for arm in arms:
        rows = {k[2:]:v for k,v in data.items() if k.startswith(arm+"_")}
        q = {k:float(v.mean()) for k,v in rows.items()}
        q.update(ratios(q))
        q["p95_position"] = float(np.quantile(rows["position"],.95))
        q["position_by_seed"] = rows["position"].mean((1,2)).tolist()
        if "kinetic" in rows:
            q["maxima"] = {k:float(rows[k].max()) for k in (*CONSERVED,"jump_max","proxy")}
            q["absolute_delta_k"] = float(np.abs(rows["delta_k"]).mean())
        out[arm] = q
    return out


def bootstrap(keys,values,number,draws=50000,seed=2026122925):
    """Resample paired seed and family counts. Twin means stay intact inside each cell."""
    rng = np.random.default_rng(np.random.SeedSequence([seed,number]))
    table = np.stack([values[k].mean(2) for k in keys],axis=-1)
    s,f,c = table.shape
    out = np.empty((draws,c),dtype=np.float64)
    size = 500
    for i in range(0,draws,size):
        n = min(size,draws-i)
        a = rng.multinomial(s,np.full(s,1./s),size=n)
        b = rng.multinomial(f,np.full(f,1./f),size=n)
        weights = (a[:,:,None]*b[:,None,:]).reshape(n,s*f).astype(np.float64)
        out[i:i+n] = (weights @ table.reshape(-1,c))/(s*f)
    return dict(zip(keys,out.T))


def interval(values):
    return np.quantile(values,[.0125,.9875]).tolist()


def summarize(data, panel):
    valid(data)
    avg = averages(data)
    tests = [k+"_position" for k in ARMS]+[arm+"_"+k for arm in "BCD"
                 for k in ("new_match","time_match","new","free","response")]+["D_new_ref"]
    rep = bootstrap(tests,data,PANELS.index(panel))
    pos = {k:rep[k+"_position"] for k in ARMS}
    baseline = min("BC",key=lambda k:avg[k]["position"])
    b = avg[baseline]
    d = avg["D"]
    reference = avg["E"]
    selected = pos["B"]<=pos["C"]
    def stronger(key):
        return np.where(selected,rep["B_"+key],rep["C_"+key])
    def gain(key):
        return 1.-d[key]/b[key]
    def f1diff(key):
        return (2.*rep["D_"+key]/np.maximum(rep["D_new"]+rep["D_new_ref"],1.e-15)
                -2.*stronger(key)/np.maximum(stronger("new")+rep["D_new_ref"],1.e-15))
    def p(arm):
        return data[arm+"_position"]
    ci = dict(gain=interval(1.-pos["D"]/np.minimum(pos["B"],pos["C"])),
              ratio_E=interval(pos["D"]/pos["E"]),
              response=interval(1.-rep["D_response"]/stronger("response")),
              free=interval(1.-rep["D_free"]/stronger("free")),
              new_f1=interval(f1diff("new_match")),time_f1=interval(f1diff("time_match")))
    ci.update({"vs_"+k:interval(1.-pos["D"]/pos[k]) for k in "ABCFGHI"})
    seed_mean = lambda arm:p(arm).mean((1,2))
    wins = int((seed_mean("D")<np.minimum(seed_mean("B"),seed_mean("C"))).sum())
    relative = gain("position")
    ratio = d["position"]/reference["position"]
    constraints = dict(absolute=relative>=.10,interval=ci["gain"][0]>0.,seeds=wins>=6,
                       original=d["position"]<avg["A"]["position"],free=gain("free")>=-.05,
                       response=gain("response")>=-.05,damage=d["new_f1"]-b["new_f1"]>=-.02)
    improved = all(constraints.values())
    compare = dict(strong=baseline,relative=relative,interval=ci,seed_wins=wins,
                   family_wins=int((p("D").mean((0,2))<p(baseline).mean((0,2))).sum()),
                   relative_A=1.-d["position"]/avg["A"]["position"],ratio_E=ratio,
                   gap_closed=(avg["A"]["position"]-d["position"])/(avg["A"]["position"]-reference["position"]),
                   response=gain("response"),free=gain("free"),new_f1=d["new_f1"]-b["new_f1"],
                   time_f1=d["time_f1"]-b["time_f1"],constraints=constraints,improved=improved,
                   equivalent=improved and ratio<=1.10 and ci["ratio_E"][1]<=1.20)
    return dict(comparison=compare,averages=avg)


def close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            close(a[k],b[k])
    elif isinstance(a,(list,float)):
        np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-11)
    else:
        assert a==b,(a,b)


def review(manifest,meta,confirm=True):
    assert set(manifest)==set(PANELS)
    total = 0
    result = {}
    for panel in PANELS:
        split,kind = panel.split("_")
        row = manifest[panel]
        n = meta["panels"][split][kind]
        assert row["families"]==n
        assert len(row["batches"])==n//64
        for i,batch in enumerate(row["batches"]):
            assert batch["start"]==i*64 and batch["families"]==64 and batch["panel"]==kind
            assert batch["split"]==split and batch["seeds"]==SEEDS and set(batch["arms"])==set(ARMS)
            assert batch["faults"]==0 and batch["residual"]<=2.e-5
        data = read_table(ROOT/"scores"/(panel+".csv.gz"),n,row["sha"])
        out = summarize(data,panel)
        if confirm:
            close(out,read(ROOT/"summary"/(panel+".json")))
        result[panel] = out
        c = out["comparison"]
        print(panel,n,c["strong"],f"gain={c['relative']:.4%}",
              f"ratio_E={c['ratio_E']:.4f}",f"improved={c['improved']}",f"equivalent={c['equivalent']}")
        total += n
    assert total==1216
    return result


def main():
    meta = source_test()
    archive = read(ROOT/"evidence.json")
    for name,value in archive.items():
        path = (ROOT/name).resolve()
        assert path.is_relative_to(ROOT.resolve()) and sha(path)==value
    review(read(ROOT/"manifest.json"),meta)
    from report import diagnostics25
    diagnostics25.check(ROOT)
    from report import multi25
    multi25.check(ROOT/"multi")
    from report.check_records25 import validate
    validate(ROOT)
    print("Verified source lock, public tables, switch constraints, bootstraps and all decision gates.")


if __name__=="__main__":
    main()
