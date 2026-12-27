"""Rebuild the independent recheck decisions and their strict data boundaries, NumPy only."""
from pathlib import Path
import numpy as np
import sys
import json
from collections import Counter
from statistics import mean,median

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
R=TOP/"results/amd_v04_refine"
P=TOP/"results/amd_v04_fusion"
sys.path.insert(0,str(SRC.parent/"v4_fusion"))
from verify_fusion import sha,read,result,table,check_queue,audit_leases,check_files,pinned,peak,same,compare
from plan14 import SOURCES,assignment,EXP,SEEDS
from rules14 import ARMS,EFFECTS,RNG,choose
from confirm_statistics import estimate,gates,summary,SECTIONS
LOCK="3913b222657972f190c6fccb3a6c0b9db589fadc6b17b9e336b0a03171e4c871"


def controls(lock):
    assert sha(R/"lock.json")==LOCK and lock["parent"]==sha(P/"lock.json")
    assert lock["weights"]==read(P/"lock.json")["weights"] and lock["options"]==sha(R/"options.json")
    assert lock["paths"]=={str(s):list(v) for s,v in ARMS.items()}
    assert lock["seeds"]==list(SEEDS) and lock["draws"]==50000
    assert lock["random"]=={str(k):v for k,v in RNG.items()}
    assert lock["sheet"]==[[3500000,3510000,3520000],2026158010] and lock["volume"]==2026153000
    a=check_queue(R,"warm",4)
    b=check_queue(R,"choose",58)
    c=check_queue(R,"practice",4)
    opt=read(R/"options.json")
    assert a["finished"]<b["registered"]<b["finished"]<opt["at"]<c["registered"]<c["finished"]<lock["at"]
    assert opt["source"]=="calibration" and opt["split"]==2026153091 and opt["program"]==sha(SRC/"calibrate14.py")
    choices={}
    for s,n in ((11,21),(12,16),(13,21),(14,4)):
        tests=[]
        for j in range(n):
            q=result(R,"choose" if j else "warm",f"calR{s}_{j}")
            assert q["stage"]==s and q["index"]==j and q["seeds"]==[101,102]
            assert q["origin"]=="calibration" and q["work_units"]==q["timing"]["n"]
            tests.append(q["rows"])
        choices[s]=tests
        z=result(R,"practice",f"reviewR{s}_101")
        assert z["status"]=="PASS" and z["source"]=="dev" and set(z["stats"])==set(ARMS[s])
    indices,costs=choose(choices)
    for stage,index in indices.items():
        k=str(stage)
        assert opt["index"][k]==index and opt["chosen"][k]==opt["predeclared_grid"][k][index]
        np.testing.assert_allclose(costs[stage],opt["costs"][k])
    assert lock["settings"]==opt["chosen"]


def panel(lock):
    q=check_queue(R,"new",42)
    data=read(R/"panel.json")
    assert data["lock"]==LOCK and lock["at"]<q["registered"]<q["finished"]<data["at"]
    assert data["independent"]==1344 and data["worlds"]==2688
    files={}
    for stage,items in SOURCES.items():
        assert lock["sources"][str(stage)]==[list(v) for v in items]
        grouped={}
        for j,(g,i) in enumerate(items):
            r=result(R,"new",f"sourceR{stage}_{j}")
            assert (r["stage"],r["group"],r["start"])==(stage,g,i)
            assert r["count"]==(16 if stage==14 else 64) and r["work_units"]==64
            if stage==11:
                assert r["quality"]==(35 if g=="stress" else 65) and r["encoded"]>0
                assert r["source"]=={"main":3500000,"low":3510000,"stress":3520000}[g]+i
            if stage>=13:
                assert r["contact"]==(0 if g=="miss" else 64)
            if stage==14:
                assert r["initial_identical"]
            grouped.setdefault(g,np.zeros(6,int))
            grouped[g]+=np.array(r["layout"])
            for f in r["files"]:
                assert f["name"] not in files and f["bytes"]>0
                files[f["name"]]=f
        assert {k:a.tolist() for k,a in grouped.items()}==data["layout"][str(stage)]
        for g,v in grouped.items():
            n={"main":256,"low":64,"miss":64,"stress":128}[g]
            assert v.tolist()==([0]*4+[64,64] if stage>=13 and g=="stress" else [n//4]*4+[0,0])
    assert len(files)==49 and files==data["files"]
    return data


def cells(stage):
    name0=None
    layout=None
    data={}
    for k in ARMS[stage]:
        parts=[]
        for suffix in ("primary","controls"):
            f=R/f"tables/FT{stage}_{k}_{suffix}.csv"
            with f.open(encoding="utf8") as stream:
                names=stream.readline().strip().split(",")
            if name0 is None:
                name0=names
            assert names==name0 and names[:3]==["scene","seed","layout"]
            a=np.loadtxt(f,delimiter=",",skiprows=1)
            assert a.shape==((256 if suffix=="primary" else 192)*8,len(names))
            parts.append(a)
        x=np.concatenate(parts).reshape(448,8,-1)
        assert np.isfinite(x).all()
        assert (x[:,:,0]==np.arange(448)[:,None]).all() and (x[:,:,1]==np.array(SEEDS)[None]).all()
        assert (x[:,:,2]==x[:,:1,2]).all()
        if layout is None:
            layout=x[:,0,2].astype(int)
        assert np.array_equal(layout,x[:,0,2])
        data[k]=x[:,:,3:]
    assert layout.min()>=0
    for g,(a,b) in SECTIONS.items():
        assert np.bincount(layout[a:b],minlength=6).tolist()==([0]*4+[64,64] if g=="stress" and stage>=13 else [(b-a)//4]*4+[0,0])
    return names[3:],data,layout
def jobs(lock,panel):
    q=check_queue(R,"score",80)
    names=[f"scoreR{s}_{i}" for s in ARMS for i in range(32 if s==14 else 16)]
    assert sorted(j["name"] for j in q["jobs"])==sorted(names) and len(set(names))==80
    assert panel["at"]<q["registered"]
    peak(q)
    origin=sha(R/"panel.json")
    inv={"data/"+k:h["sha"] for k,h in panel["files"].items()}


    bills=table(R,"timing")
    timing={(int(v["stage"]),v["path"],int(v["seed"]),int(v["batch"])):v for v in bills}
    assert len(timing)==len(bills)==56*15+224*2
    starts={a["worker"]:a for a in q["leases"] if a["kind"]=="lock"}
    ends={a["worker"]:a for a in q["leases"] if a["kind"]=="release"}
    counts=Counter()
    steps=Counter()
    visits=set()
    for j in q["jobs"]:
        worker=j["worker"]
        assert starts[worker]["gpu"]==j["slot"]==ends[worker]["gpu"]
        assert starts[worker]["at"]<=j["started"]<=j["finished"]<=ends[worker]["at"]
        x=result(R,"score",j["name"])
        s=int(j["arm"][-2:])
        seed,batches=assignment(s,j["seed"])
        assert x["seed"]==seed and list(batches)==x["blocks"] and x["panel"]==origin
        assert x["stage"]==s and x["index"]==j["seed"] and x["name"]==f'r{s}_{j["seed"]}.npz'
        assert x["warmup"]>0 and x["setup"]>0 and len(batches)==len(x["logs"])
        inv["stats/"+x["name"]]=x["sha"]
        amount=0
        for z,no in zip(x["logs"],batches):
            parent=11 if s==12 else s
            assert z["batch"]==no and (z["group"],z["offset"])==SOURCES[parent][no]
            assert (s,seed,no) not in visits
            visits.add((s,seed,no))
            if s!=11:
                assert z["input_hash"]==result(R,"new",f"sourceR{parent}_{no}")["sensor"]
            assert set(z["paths"])==({"joint","engaged"} if s==14 else set(ARMS[s]))
            for i,(arm,r) in enumerate(z["paths"].items()):
                t=timing[s,arm,seed,no]
                assert t["group"]==z["group"] and i==int(t["order"]) and int(t["worlds"])==r.get("worlds",64)
                assert r["n"]==64 and r["finite"] and not r["violations"]
                assert r["residual"]<=(2.e-5 if s>=13 else 32.*np.finfo(np.float32).eps)
                for k in ("seconds","peak","post_s","residual","gpu_ms"):
                    same(t[k],r[k])
                same(t["rates"],64./r["seconds"])
                amount+=int(t["worlds"])
        assert amount==x["work_units"] and amount*EXP[s]==x["scored_steps"]
        counts[s]+=amount
        steps[s]+=amount*EXP[s]
    assert len(visits)==56*3+224
    assert [counts[s] for s in ARMS]==[21504,14336,17920,114688]
    assert sum(steps.values())==25804800
    a=read(R/"tables/summary.json")
    assert a["trajectories"]==sum(counts.values())==168448 and a["substeps"]==sum(steps.values())
    assert a["lock"]==LOCK and a["panel"]==origin and a["violations"]==a["astra_calls"]==0
    inventory=read(R/"tables/inventory.json")
    assert inventory["program"]==a["program"]==sha(SRC/"report14r.py")
    assert len(inv)==129 and inv==inventory["files"]
    use=audit_leases(R)
    assert use["scored_rollouts"]==a["trajectories"] and use["scored_substeps"]==a["substeps"]
    assert use["script_sha"]==sha(SRC.parent/"v3_p32x/budgetx.py")
    for row in table(R,"performance"):
        items=[t for t in bills if (t["stage"],t["path"],t["group"])==(row["stage"],row["path"],"main")]
        seconds=[float(t["seconds"]) for t in items]
        assert len(items)==int(row["batches"])==(128 if row["stage"]=="14" else 32)
        same(row["rate"],64*len(items)/sum(seconds))
        same(row["median"],median(seconds))
        same(row["p95"],np.quantile(seconds,.95))
        same(row["peak"],max(float(t["peak"]) for t in items))
        assert int(row["worlds"])==sum(int(t["worlds"]) for t in items)
    return use


def confirm_intervals(stage,names,data,decisions):
    for group in ("main","stress"):
        tests=[v for v in decisions if v["group"]==group]
        if not tests:
            continue
        a,b=SECTIONS[group]
        n=b-a
        mat=np.stack([(data[v["left"]]-data[v["right"]])[a:b,:,names.index(v["metric"])] for v in tests],-1)
        rng=np.random.default_rng(RNG[stage]+int(group=="stress"))
        means=[]
        for _ in range(100):
            scene=rng.multinomial(n,np.full(n,1/n),500)
            seed=rng.multinomial(8,np.full(8,.125),500)
            by_seed=(scene@mat.reshape(n,-1)).reshape(500,8,-1)/n
            means.append((by_seed*seed[...,None]).sum(1)/8.)
        low,high=np.quantile(np.vstack(means),[.0125,.9875],axis=0)
        for j,t in enumerate(tests):
            same(t["lo"],low[j]);same(t["hi"],high[j])


def main(hashes=True):
    assert __debug__
    n=check_files(R,SRC) if hashes else 0
    spec=pinned("lock.json",R,SRC)
    controls(spec)
    data=panel(spec)
    use=jobs(spec,data)
    assert not set(x["sha"] for x in data["files"].values())&set(x["sha"] for x in read(P/"panel.json")["files"].values())
    alltests=[]
    pairs=[]
    frames=table(R,"trajectory")
    for stage in ARMS:
        names,matrix,ids=cells(stage)
        if stage==11:
            layout=ids
        if stage==12:
            assert np.array_equal(layout,ids)
        rows=[]
        seeds=[]
        for label,v in matrix.items():
            if stage==11:
                def col(name):
                    return v[:,:,names.index(name)]
                np.testing.assert_allclose(col("drag255"),col("earlier")+col("later"),rtol=1e-5,atol=5e-5)
                assert max(np.abs(col(k)).max() for k in ("kin_closure","closure"))<2e-6
                if label.endswith("_force"):
                    baseline=matrix[label.split("_")[0]+"_LATCH"]
                    for k in ("post48","early_survivor"):
                        assert np.array_equal(col(k),baseline[:,:,names.index(k)])
            if stage==14:
                assert v[256:320,:,names.index("surprise")].max()<.001
            for g,(a,b) in SECTIONS.items():
                rows.append(summary(stage,g,label,v[a:b],names))
                for j,seed in enumerate(SEEDS):
                    seeds.append(dict(seed=seed,**summary(stage,g,label,v[a:b,j:j+1],names)))
                series=np.array([float(q["pos"]) for q in frames if q["group"]==g and q["path"]==label and int(q["stage"])==stage])
                assert len(series)==(33 if stage<=12 else 41)
                same(series[-1],rows[-1]["pos"])
                assert np.isclose(series[17 if stage<=12 else 25:].mean(),rows[-1]["window"],rtol=2e-6,atol=1e-9)
        compare(table(R,f"metrics_FT{stage}"),rows)
        compare(table(R,f"seeds_FT{stage}"),seeds)
        gap=estimate(stage,"main",matrix,names)+estimate(stage,"stress",matrix,names)
        tests=gates(stage,rows,gap)
        confirm_intervals(stage,names,matrix,tests)
        pairs.extend(gap)
        alltests.extend(tests)
        print("PASS retest",stage,len(matrix),"arms",[(g["left"],g["right"],g["passed"]) for g in tests],flush=True)
    compare(table(R,"gates"),alltests)
    compare(table(R,"paired"),pairs)
    print("PASS recheck",n,"files",use["scored_rollouts"],"trajectories,",use["scored_substeps"],"substeps",len(pairs),"contrasts")


if __name__=="__main__":
    main()
