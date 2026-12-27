"""Offline, NumPy-only replay of the precommitted evidence, timing and statistical decisions."""
import csv
import json
import sys
import hashlib
from pathlib import Path
from statistics import mean,median
from collections import Counter
import numpy as np

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
R=TOP/"results/amd_v04_fusion"
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import check_files,audit_leases,sha,pinned,read,result,check_queue,table
from plan14 import ARMS,SOURCES,SEEDS,EXP,assignment,schedule_jobs,RANDOM
from statistics14 import PRIMARY,SECTIONS,estimate,gates,summary
LOCK="e19295862d82ff3edf1fa86cbd97c5e421fc46c469d9ec3bd3b44122156e62ba"


def same(a,b):
    if b is None:
        assert a is None or a=="",a
    elif isinstance(b,(str,bool)):
        assert str(a)==str(b),(a,b)
    else:
        assert np.isclose(float(a),float(b),rtol=1e-8,atol=1e-11),(a,b)


def compare(a,b):
    assert len(a)==len(b),(len(a),len(b))
    for got,expected in zip(a,b):
        assert got.keys()==expected.keys()
        for k,v in expected.items():
            same(got[k],v)


def peak(q):
    jobs=q["jobs"]
    maximum=0
    for j in jobs:
        current=[v["slot"] for v in jobs if v["started"]<=j["started"]<v["finished"]]
        assert len(current)==len(set(current))
        maximum=max(maximum,len(current))
    return maximum


def training(lock):
    assert sha(R/"lock.json")==LOCK
    assert lock["parents"]==[sha(R.parent/("amd_v04_"+k)/"lock.json") for k in ("wave","revision")]+[
                                      read(R.parent/"amd_v04_delivery/package.json")["sha"]]
    assert lock["seeds"]==list(SEEDS) and lock["draws"]==50000
    assert lock["random"]=={str(k):v for k,v in RANDOM.items()}
    assert lock["paths"]=={str(k):list(v) for k,v in ARMS.items()}
    assert lock["primary"]==sha(R/"strategy.json") and lock["sparse"]==sha(R/"sparse.json")
    allq={}
    for phase,n in (("base",4),("devcache-r1",3),("cache",40),("pilot",4),("fit",32),("tune",26),
                    ("guard",8),("sparse",12),("practice",4)):
        q=check_queue(R,phase,n)
        assert q["registered"]<q["finished"]<lock["at"]
        allq[phase]=q
    prev=read(R/"devcache/queue.json")
    assert sorted((j["name"],j.get("error")) for j in prev["jobs"] if j["status"]=="failed")==[
                     ("cache12_0","KeyError"),("cache13_0","ValueError"),("cache14_0","ValueError")]
    assert {j["name"] for j in allq["devcache-r1"]["jobs"]}=={j["name"] for j in prev["jobs"] if j["status"]=="failed"}
    assert allq["base"]["finished"]<prev["registered"]<prev["finished"]<allq["devcache-r1"]["registered"]
    assert peak(allq["fit"])==4 and peak(allq["base"])==4
    strat=read(R/"strategy.json")
    sparse=read(R/"sparse.json")
    assert strat["source"]=="fit+dev+cal" and sparse["source"]=="cal"
    assert strat["program"]==sha(SRC/"audit14.py") and sparse["script"]==sha(SRC/"tune11.py")
    assert strat["at"]<sparse["at"]<lock["at"]
    assert lock["settings"]==dict(strat["settings"],selective=sparse["settings"])
    hashes={}
    shards={}
    for stage in ARMS:
        baseline=result(R,"base",f"baseline{stage}_101")
        assert baseline["work_units"]==256 and baseline["source"]=="dev+fit"
        assert [v["warmup"] for v in baseline["rows"]]==[True,False,False,False]
        assert all(v["n"]==64 and v["finite"] and not any(v["violations"]) for v in baseline["rows"])
        same(baseline["rate"],192/sum(v["seconds"] for v in baseline["rows"][1:]))
        n=16 if stage==14 else 8
        total=0
        for j in range(n+1):
            phase="cache" if j else ("devcache" if stage==11 else "devcache-r1")
            d=result(R,phase,f"cache{stage}_{j}")
            assert d["group"]==("fit" if j else "dev") and d["shard"]==max(j-1,0)
            assert d["name"] not in shards and d["teacher"] in SEEDS
            shards[d["name"]]=d["sha"]
            if j:
                total+=d["rows"]
        pilot=result(R,"pilot",f"pilot{stage}_101")
        assert total==pilot["fit"] and len(pilot["probes"])==3
        for trial in pilot["probes"]:
            eager,graph=trial["eager"],trial["graph"]
            assert eager["batch"]==graph["batch"]
            delta=np.abs(np.subtract(eager["loss_trace"],graph["loss_trace"])).mean()
            delta/=max(np.abs(eager["loss_trace"]).mean(),1.e-8)
            same(delta,graph["mean_loss_relative_difference"])
            assert trial["selected"]==("graph" if graph["rate"]>1.02*eager["rate"] and delta<.03 else "eager")
        best=max(pilot["probes"],key=lambda q:q[q["selected"]]["rate"])
        assert best["selected"]==pilot["selected"] and best["eager"]["batch"]==pilot["batch"]
        for seed in SEEDS:
            v=result(R,"fit",f"fit{stage}_{seed}")
            assert v["stage"]==stage and v["seed"]==seed and v["n"]==total
            assert v["batch"]==pilot["batch"] and v["graph"]==(pilot["selected"]=="graph")
            assert v["epochs"]=={11:12,12:16,13:36,14:30}[stage]
            assert set(v["models"])==({"V","VD"} if stage==12 else {"main"})
            for name,a in v["models"].items():
                trace=np.array(a["loss"])
                assert trace.shape==(v["epochs"],2) and np.isfinite(trace).all()
                assert a["choice"]==int(trace[:,1].argmin())+1 and min(trace[:,1])==a["best"]
                assert a["name"]==f"f{stage}_{name}_{seed}.pt"
                hashes[a["name"]]=a["sha"]
        for seed in (101,102):
            g=result(R,"guard",f"guard{stage}_{seed}")
            assert g["status"]=="PASS" and g["source"]=="dev" and g["settings"]==lock["primary"]
            if stage==11:
                assert g["prefix_equal"] and g["parity"] and g["energy"]
            if stage==12:
                assert g["no_depth_leak"] and g["causal"]
            if stage==13:
                assert all(g[k] for k in ("blank_exact","log_exact","causal","duplicate_blocked"))
                assert min(g[k] for k in ("step9","different_first","different_impulse","different_hit"))>0
            if stage==14:
                assert g["permutation"]<.00015
                assert all(g[k] for k in ("temporal","uniform","identical_exterior","identical_packets"))
        p=result(R,"practice",f"practice{stage}_101")
        assert p["source"]=="dev" and p["status"]=="PASS" and set(p["paths"])==set(ARMS[stage])
    assert hashes==strat["weights"]==lock["weights"] and len(set(hashes.values()))==40
    assert shards==strat["cache"] and len(shards)==44


def calibration():
    strat=read(R/"strategy.json")
    sparse=read(R/"sparse.json")
    settings=strat["settings"]
    def rows(stage,n):
        values=[]
        for j in range(n):
            data=result(R,"tune",f"tune{stage}_{j}")
            assert data["source"]=="cal" and data["seeds"]==[101,102]
            a,b=data["measurements"]
            for k,v in data["avg"].items():
                if stage==14:
                    np.testing.assert_allclose((np.array(a[k])+b[k])*.5,v)
                else:
                    for name,num in v.items():
                        same(num,.5*(a[k][name]+b[k][name]))
            values.append(data["avg"])
        return values
    dense=rows(11,9)
    tests=[result(R,"sparse",f"challenge11_{j}") for j in range(12)]
    assert all(q["source"]=="cal" for q in tests)
    for records,expected in ((dense[:-1],strat["costs"]["memory"]),([q["avg"] for q in tests],sparse["cost"])):
        v=[]
        for j,row in enumerate(records):
            failed=0
            objectives=[]
            for name,q in row.items():
                ref=dense[-1][name]
                for k,margin in (("drag255",.95),("pos",1.02),("kin_abs",1.05),("lost255",1.05)):
                    failed+=int(q[k]>margin*ref[k])
                failed+=int(q["f1"]<ref["f1"]-.01)
                objectives.append(.40*q["drag255"]/ref["drag255"]+.25*q["pos"]/ref["pos"]+
                            .15*q["kin_abs"]/ref["kin_abs"]+.1*q["lost255"]/ref["lost255"]+.1*(1-q["f1"]))
            v.append((failed,mean(objectives),j))
        np.testing.assert_allclose(v,expected)
    assert settings["memory"]==[0.,.45,.15,0.] and min(strat["costs"]["memory"])[2]==0
    assert tests[min(sparse["cost"])[2]]["policy"]==sparse["settings"]
    optical=rows(12,7)
    for arm in ("V","VD"):
        def objective(q):
            return q["pos"]+.25*q["vel"]+.000002*q["early_survivor"]
        values=[.75*objective(u[arm+"jpeg"])+.25*objective(u[arm+"clear"]) for u in optical]
        np.testing.assert_allclose(values,strat["costs"][arm])
        assert settings[arm]==(.002,.003,.0045,.0065,.010,.018,.040)[np.argmin(values)]
    values=[q["motion"] for q in rows(13,9)]
    e=[a["pos"]+.12*a["vel"]+.015*(1-a["f1"]) for a in values]
    np.testing.assert_allclose(e,strat["costs"]["motion"])
    assert settings["velocity"]==(.70,.85,1.,1.15)[np.argmin(e[:4])]
    assert settings["fixed"]==[[.6,.25],[.72,.43],[.84,.43],[.92,.65],[.95,.84]][np.argmin(e[4:])]
    for k,v in rows(14,1)[0].items():
        assert settings[k]==(.25,.5,.75,1.,1.5,2.,3.,5.)[np.argmin(v)]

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
            r=result(R,"new",f"source{stage}_{j}")
            assert (r["stage"],r["group"],r["start"])==(stage,g,i)
            assert r["count"]==(16 if stage==14 else 64) and r["work_units"]==64
            if stage==11:
                assert r["quality"]==(35 if g=="stress" else 65) and r["encoded"]>0
                assert r["source"]=={"main":3400000,"low":3410000,"stress":3420000}[g]+i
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


def jobs(lock,panel):
    q=check_queue(R,"score",80)
    names=[f"score{s}_{i}" for s,i,_ in schedule_jobs()]
    assert [j["name"] for j in q["jobs"]]==names and len(set(names))==80
    assert panel["at"]<q["registered"]
    peak(q)
    origin=sha(R/"panel.json")
    inv={"data/"+k:h["sha"] for k,h in panel["files"].items()}
    inv.update({"work/"+k:h for k,h in read(R/"strategy.json")["cache"].items()})
    inv.update({"models/"+k:h for k,h in lock["weights"].items()})
    bills=table(R,"timing")
    timing={(int(v["stage"]),v["path"],int(v["seed"]),int(v["batch"])):v for v in bills}
    assert len(timing)==len(bills)==56*35+224*3
    feedback={(a["baseline"],int(a["seed"]),int(a["batch"])):a for a in table(R,"feedback")}
    assert len(feedback)==224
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
        assert x["stage"]==s and x["index"]==j["seed"] and x["name"]==f's{s}_{j["seed"]}.npz'
        assert x["warmup"]>0 and x["setup"]>0 and len(batches)==len(x["logs"])
        inv["stats/"+x["name"]]=x["sha"]
        amount=0
        for z,no in zip(x["logs"],batches):
            parent=11 if s==12 else s
            assert z["batch"]==no and (z["group"],z["offset"])==SOURCES[parent][no]
            assert (s,seed,no) not in visits
            visits.add((s,seed,no))
            if s!=11:
                assert z["input_hash"]==result(R,"new",f"source{parent}_{no}")["sensor"]
            if s==13:
                assert set(z["feedback"])=={"open","single","fixed","early"}
                for arm,v in z["feedback"].items():
                    f=feedback[arm,seed,no]
                    assert all(0<=k<=64 for k in v.values()) and all(int(f[k])==b for k,b in v.items())
            assert set(z["paths"])==({"known","biased","joint"} if s==14 else set(ARMS[s]))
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
    assert [counts[s] for s in ARMS]==[43008,43008,39424,86016]
    assert sum(steps.values())==31080448
    a=read(R/"tables/summary.json")
    assert a["trajectories"]==sum(counts.values())==211456 and a["substeps"]==sum(steps.values())
    assert a["lock"]==LOCK and a["panel"]==origin and a["violations"]==a["astra_calls"]==0
    inventory=read(R/"tables/inventory.json")
    assert inventory["program"]==a["program"]==sha(SRC/"export14.py")
    assert len(inv)==213 and inv==inventory["files"]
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

def crosscheck(stage,data,names,gate):
    # Distinct computation: apply seed weights after averaging over sampled scene weights.
    blocks=[]
    for g in gate:
        q=names.index(g["metric"])
        blocks.append(data[g["left"]][:256,:,q]-data[g["right"]][:256,:,q])
    v=np.stack(blocks,-1)
    rng=np.random.default_rng(RANDOM[stage])
    out=[]
    for repeat in range(100):
        scene=rng.multinomial(256,np.full(256,1/256),500)
        seed=rng.multinomial(8,np.full(8,1/8),500)
        avg=(scene@v.reshape(256,-1)).reshape(500,8,-1)/256.
        out.append(np.einsum("ns,nsm->nm",seed,avg)/8.)
    z=np.concatenate(out,0)
    p=.00625 if stage==11 else .0125
    lo,hi=np.quantile(z,[p,1.-p],axis=0)
    for j,g in enumerate(gate):
        same(g["lo"],lo[j])
        same(g["hi"],hi[j])


def main(manifest=True):
    assert __debug__
    count=check_files(R,SRC) if manifest else 0
    spec=pinned("lock.json",R,SRC)
    training(spec)
    calibration()
    p=panel(spec)
    use=jobs(spec,p)
    frames=table(R,"trajectory")
    expected=[]
    pairs=[]
    adjudication=[]
    for stage in ARMS:
        names,data,ids=cells(stage)
        if stage==11:
            sheets=ids
        if stage==12:
            assert np.array_equal(ids,sheets)
        rows=[]
        seeds=[]
        for k,v in data.items():
            def col(name):
                return v[:,:,names.index(name)]
            if stage==11:
                np.testing.assert_allclose(col("drag255"),col("earlier")+col("later"),rtol=1e-5,atol=5e-5)
                assert max(np.abs(col(n)).max() for n in ("closure","kin_closure"))<2.e-6
                base=data[k.split("_")[0]+"_LATCH"]
                if not k.endswith("_HR"):
                    assert np.array_equal(col("post48"),base[...,names.index("post48")])
                    assert np.array_equal(col("early_survivor"),base[...,names.index("early_survivor")])
            if stage==12:
                assert np.array_equal(col("accepted"),col("wrong")+col("correct"))
                assert (col("accepted")<=6400).all() and (col("correct")<=col("eligible")).all()
            if stage==13 and k=="log":
                for n in ("pos","vel","impulse","j_err","tp","fp","fn","events","hit","kin_abs","window"):
                    assert np.array_equal(col(n),data["open"][:,:,names.index(n)])
            if stage==14:
                if k=="prior":
                    for n in ("material","link","joint"):
                        assert (col(n)==.25).all()
                    assert (col("missing_mismatch")==24.5).all()
                if k in ("learned","joint","explicit","biased"):
                    assert col("surprise")[256:320].max()<.001
            for g,(a,b) in SECTIONS.items():
                rows.append(summary(stage,g,k,v[a:b],names))
                for j,seed in enumerate(SEEDS):
                    seeds.append(dict(seed=seed,**summary(stage,g,k,v[a:b,j:j+1],names)))
                f=[row for row in frames if int(row["stage"])==stage and row["path"]==k and row["group"]==g]
                values=np.array([float(q["pos"]) for q in f])
                t0=32 if stage<13 else 0
                assert [int(w["frame"]) for w in f]==list(range(t0,65 if stage<13 else 41))
                same(values[-1],rows[-1]["pos"])
                assert np.isclose(values[17 if stage<=12 else 25:].mean(),rows[-1]["window"],rtol=2e-6,atol=1e-9)
                anchors={16:"post48",20:"pos4",24:"pos8"} if stage<=12 else {8:"motion",14:"recovery",24:"stop",32:"mid"}
                for ix,name in anchors.items():
                    same(values[ix],rows[-1][name])
        compare(table(R,f"metrics_FT{stage}"),rows)
        compare(table(R,f"seeds_FT{stage}"),seeds)
        if stage==14:
            series=table(R,"timeline")
            assert len(series)==6*3*8*8
            for group,arm in (("known","learned"),("biased","biased"),("joint","joint"),("known_explicit","explicit"),
                              ("joint_explicit","joint_explicit")):
                for key,(a,b) in SECTIONS.items():
                    for j,seed in enumerate(SEEDS):
                        rec=[q for q in series if q["path"]==group and q["group"]==key and int(q["seed"])==seed]
                        assert [int(q["step"]) for q in rec]==[8,20,32,44,56,68,80,96]
                        for name in ("material","link","joint"):
                            assert np.isclose(float(rec[-1][name]),data[arm][a:b,j,names.index(name)].mean(),atol=3e-7)
        contrasts=estimate(stage,"main",data,names)+estimate(stage,"stress",data,names)
        tests=gates(stage,rows,contrasts)
        crosscheck(stage,data,names,tests)
        pairs.extend(contrasts)
        adjudication.extend(tests)
        print("PASS reconstruct",stage,len(data),"arms,",[(g["left"],g["passed"]) for g in tests],flush=True)
    compare(table(R,"paired"),pairs)
    compare(table(R,"gates"),adjudication)
    print("PASS FT11-14",count,"files,",use["scored_rollouts"],"physics rollouts,",use["scored_substeps"],
          "steps,",len(pairs),"contrasts and all lease receipts",flush=True)


if __name__=="__main__":
    main()
