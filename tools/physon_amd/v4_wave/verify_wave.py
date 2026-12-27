"""Offline NumPy verification of the three concurrent experiments and their job ownership."""
import csv
from pathlib import Path
import sys
from statistics import mean,median
import numpy as np
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
R=ROOT/"results/amd_v04_wave"
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import sha,read,table,pinned,check_files,check_queue,result,audit_leases
from analyse import PATHS,STAGES,STATE,PRIMARY,contrast,metrics,decide,GROUPS
import correct9
SEEDS=list(range(101,109))


def same(a,b):
    if b is None:
        assert a in ("",None),(a,b)
    elif isinstance(b,(str,bool)):
        assert str(a)==str(b),(a,b)
    else:
        assert np.isclose(float(a),float(b),rtol=2.e-8,atol=2.e-11),(a,b)


def equal_rows(actual,expected):
    assert len(actual)==len(expected),(len(actual),len(expected))
    for a,e in zip(actual,expected):
        for k,v in e.items():
            same(a[k],v)


def overlap(q):
    jobs=[(j["arm"],j["started"],j["finished"],j["slot"]) for j in q["jobs"] if "finished" in j]
    def simultaneous(t):
        return {k for k,a,b,gpu in jobs if a<=t<b}
    return max((len(simultaneous(a)) for _,a,_,_ in jobs),default=0)


def training(lock):
    assert lock["parent"]==sha(R.parent/"amd_v04_ft7d/lock.json")
    assert lock["release"]==read(R.parent/"amd_v04_release7/package.json")["sha"]
    assert lock["prepared"]==sha(R/"prepared.json") and lock["strategy"]==sha(R/"strategy.json")
    assert lock["seeds"]==SEEDS and lock["paths"]=={k:list(a) for k,a in PATHS.items()}
    prep=read(R/"prepared.json")
    assert len(prep["files"])==40 and prep["script"]==sha(SRC/"paper.py")
    for phase,n in (("first",1),("prepare",9)):
        for j in check_queue(R,phase,n)["jobs"]:
            t=result(R,phase,j["name"])
            assert t["batch"]==16 and t["work_units"]==64 and len(t["files"])==4
            for item in t["files"]:
                assert prep["files"][item["name"]]==item
    pilot=read(R/"pilot/queue.json")
    assert [(v["arm"],v["error"]) for v in pilot["jobs"] if v["status"]=="failed"]==[("probe10","RuntimeError")]
    assert overlap(pilot)==3
    a=result(R,"pilot","probe8_101")
    b=result(R,"pilot","probe9_101")
    c=result(R,"pilot-r1","probe10_101")
    assert check_queue(R,"pilot-r1",1)["finished"]<check_queue(R,"fit",24)["registered"]
    assert a["baseline"] and all(v["status"]=="PASS" for v in (a,b,c))
    assert c["nodes"]==186 and c["bonds"]==1504 and c["cross"]==5400 and len(c["cache"])==9
    for q,series in ((b["train"],"trials"),(c["train"],"profiles")):
        selected=max(q[series],key=lambda t:t[t["selected"]]["rate"])
        assert selected["eager"]["batch"]==q["batch"]
        assert (selected["selected"]=="graph")==q["graph"]
        assert selected["graph"]["mean_loss_relative_difference"]<.03
    fit=check_queue(R,"fit",24)
    assert overlap(fit)==3
    strategy=read(R/"strategy.json")
    assert lock["weights"]==strategy["models"] and len(set(lock["weights"].values()))==40
    scores=[]
    for i in range(8):
        u=result(R,"fit",f"tune8_{i}")
        assert u["split"]=="cal" and len(u["rows"])==4
        for row in u["rows"]:
            v=row["values"]
            obj=.32*v["end"]/.014+.16*v["velocity"]/.014+.25*v["energy"]/.00015+.14*(1.-v["f1"])+.06*v["support"]/180.+.07*v["leak"]/600.
            same(v["objective"],obj)
        scores.append(mean(v["values"]["objective"] for v in u["rows"]))
    cfg=strategy["confidence"]
    np.testing.assert_allclose(scores,cfg["cost"])
    assert int(np.argmin(scores))==cfg["index"]
    assert cfg["values"]==result(R,"fit",f'tune8_{cfg["index"]}')["settings"]
    for s in SEEDS:
        v=result(R,"fit",f"fit9_{s}")
        z=result(R,"fit",f"fit10_{s}")
        assert v["batch"]==b["train"]["batch"] and z["batch"]==c["train"]["batch"]
        assert set(v["models"])=={"S","V","D","VD"} and z["params"]==11479
        assert v["work_units"]==4*512*9 and z["work_units"]==512*14*22
        for key,item in v["models"].items():
            assert lock["weights"][f"cam{key}_{s}.pt"]==item["hash"] and item["params"]==12419
            trace=[p["dev"] for p in item["curve"]]
            assert len(trace)==9 and np.argmin(trace)+1==item["choice"] and min(trace)==item["best"]
        trace=[p["dev"] for p in z["trace"]]
        assert len(trace)==22 and z["choice"]==np.argmin(trace)+1 and z["best"]==min(trace)
        assert lock["weights"][f"volume_{s}.pt"]==z["hash"]
    guard=check_queue(R,"guard",6)
    assert fit["finished"]<strategy["at"]<guard["registered"] and guard["finished"]<lock["at"]
    for s in (101,102):
        v=result(R,"guard",f"qual8_{s}")
        assert v["parity"] and v["source"]=="dev"
        for name,values in v["intervention"].items():
            assert values["zero_force"] and values["locked"]>0 and values["pairs"]>0
            assert values["recoveries"]==(0 if name=="HOLD" else values["pairs"])
        f=result(R,"guard",f"qual9_{s}")
        assert f["blocked"] and f["hidden_targets"] and f["blank"] and f["duplicate"] and f["future_gap"]>0
        h=result(R,"guard",f"qual10_{s}")
        assert h["zero_contact"] and h["rotation_gap"]<.0001 and len(h["numpy"])==4
        assert all(t["position"]<.0002 and t["velocity"]<.0004 and not t["different_breaks"] for t in h["numpy"])


def panel(root,lock,extra=False):
    z=read(root/"panel.json")
    assert z["lock"]==sha(root/"lock.json")
    first=check_queue(root,"new",7 if extra else 14)
    jobs=check_queue(root,"score",16 if extra else 48)
    assert lock["at"]<first["registered"]<first["finished"]<z["at"]<jobs["registered"]
    assert z["modes"]=={"main":[64]*4,"low":[16]*4,"stress":[32]*4}
    seen=set()
    for j in range(7):
        g="main" if j<4 else "low" if j==4 else "stress"
        k={"main":0,"low":1,"stress":2}[g]
        a=result(root,"new",("createR" if extra else "paper")+f"_{j}")
        assert a["group"]==g and a["sigma"]==(.35 if k==2 else .25)
        assert a["seed"]==(3300000 if extra else 3200000)+10000*k+a["offset"]
        assert a["schedule"]==(2026128201 if extra else 2026128104)+k
        assert len(a["files"])==4
        for x in a["files"]:
            assert z["files"][x["name"]]==x and x["name"] not in seen
            seen.add(x["name"])
        if not extra:
            b=result(root,"new",f"scene10_{j}")
            assert b["group"]==("miss" if g=="low" else g)
            assert b["contact"]==(0 if j==4 else 64)
            assert b["source"]==2026129703+k and b["n"]==64
            assert z["volumes"][b["name"]]==b["sha"]
            assert not any(b["reference"]["violations"]+b["refined"]["violations"])
    assert len(seen)==len(z["files"])==28
    if not extra:
        assert len(z["volumes"])==7 and z["unique"]==896
        assert z["layouts"]=={"main":[64]*4+[0,0],"miss":[16]*4+[0,0],"stress":[0]*4+[64,64]}
    return jobs

def score_jobs(root,jobs,extra=False):
    delegated={}
    leases={v["worker"]:v for v in jobs["leases"] if v["kind"]=="lock"}
    closes={v["worker"]:v for v in jobs["leases"] if v["kind"]=="release"}
    if not extra:
        q=read(root/"extra/queue.json")
        assert q["sources"]["elastic.py"]==sha(SRC/"elastic.py")
        assert q["parent"]=="score" and q["jobs"]==[] and not any(q["codes"].values())
        assert all(q["sources"][k]==h for k,h in jobs["sources"].items())
        assert jobs["registered"]<q["registered"]<q["finished"]<jobs["finished"]
        delegated={j["name"]:j for j in q["claimed"]}
        assert len(delegated)==len(q["claimed"])==24
        leases.update({v["worker"]:v for v in q["leases"] if v["kind"]=="lock"})
        closes.update({v["worker"]:v for v in q["leases"] if v["kind"]=="release"})
    tags=("mainR",) if extra else ("score8","score9","score10")
    active={x["name"] for x in jobs["jobs"]}
    assert len(active)==len(jobs["jobs"]) and active=={f"{t}_{j}" for t in tags for j in range(16)}
    assert delegated.keys()<=active
    reported=table(root,"timing")
    costs={(w["path"],int(w["seed"]),int(w["batch"])):w for w in reported}
    size=(13 if extra else 19)
    assert len(reported)==len(costs)==56*size
    count=steps=0
    for j in jobs["jobs"]:
        key=j["name"]
        w=j["worker"]
        assert j["slot"]==leases[w]["gpu"] and leases[w]["at"]<=j["started"]<j["finished"]<=closes[w]["at"]
        if w.startswith("extra-"):
            assert delegated[key]==j
        else:
            assert key not in delegated
        r=result(root,"score",key)
        i=j["seed"]
        assert r["blocks"]==(list(range(4)) if i<8 else [4,5,6]) and r["seed"]==101+i%8
        assert r["panel"]==sha(root/"panel.json") and len(r["hash"])==64
        count+=r["work_units"]
        steps+=r["scored_steps"]
        assert r["scored_steps"]==r["work_units"]*(160 if j["arm"]=="score10" else 128)
        for a in r["logs"]:
            for k,v in a["paths"].items():
                t=costs[k,r["seed"],a["batch"]]
                assert v["n"]==64 and v["finite"] and not any(v["violations"])
                assert max(v["residual"])<=(2.e-5 if j["arm"]=="score10" else 32*np.finfo(np.float32).eps)
                same(t["seconds"],v["seconds"])
                same(t["gpu_ms"],v["gpu_ms"])
                same(t["peak"],v["peak"])
    for row in table(root,"performance"):
        g=[x for x in reported if x["path"]==row["path"] and x["group"]=="main"]
        assert len(g)==32
        times=[float(v["seconds"]) for v in g]
        same(row["median"],median(times))
        same(row["p95"],np.quantile(times,.95))
        same(row["peak"],max(float(t["peak"]) for t in g))
        same(row["rate"],2048/sum(times))
    summary=read(root/"tables/summary.json")
    use=audit_leases(root)
    assert count==size*448*8==summary["trajectories"]==use["scored_rollouts"]
    assert steps==summary["substeps"]==use["scored_substeps"] and summary["violations"]==0
    assert summary["lock"]==sha(root/"lock.json") and summary["panel"]==sha(root/"panel.json")
    return summary


def read_cells(root,paths):
    names={}
    data={}
    layouts={}
    for stage,keys in paths.items():
        data[stage]={}
        for k in keys:
            items=[]
            for section in ("primary","controls"):
                f=root/f"tables/{stage}_{k}_{section}.csv"
                with f.open(encoding="utf8") as h:
                    head=next(csv.reader(h))[3:]
                assert names.setdefault(stage,head)==head
                items.append(np.loadtxt(f,delimiter=",",skiprows=1))
            x=np.concatenate(items).reshape(448,8,-1)
            assert np.isfinite(x).all()
            assert (x[...,0]==np.arange(448)[:,None]).all() and (x[...,1]==np.arange(101,109)).all()
            assert (x[...,2]==x[:,:1,2]).all()
            if stage not in layouts:
                layouts[stage]=x[:,0,2]
            assert np.array_equal(x[:,0,2],layouts[stage])
            v=x[...,3:]
            def col(name):
                return v[...,head.index(name)]
            true="true_breaks" if stage=="FT10" else "future_true"
            assert np.array_equal(col("tp")+col("fn"),col(true))
            assert (col(true)==col(true)[:,:1]).all()
            if stage!="FT10":
                assert np.array_equal(col("all_tp")+col("all_fp"),col("physical")+col("direct")+col("inferred"))
            if stage=="FT8":
                assert abs(col("closure")).max()<=2.e-6
                assert np.array_equal(col("retract_correct")+col("retract_wrong"),col("retracted"))
                if not k.endswith("_HR"):
                    assert not col("inferred").any()
            if stage=="FT9":
                assert not col("direct").any()
            data[stage][k]=v
    assert np.array_equal(layouts["FT8"],layouts["FT9"])
    for stage,x in layouts.items():
        for g,(a,b) in GROUPS.items():
            if stage=="FT10" and g=="stress":
                assert np.bincount(x[a:b].astype(int)).tolist()==[0,0,0,0,64,64]
            else:
                assert np.bincount(x[a:b].astype(int)).tolist()==[(b-a)//4]*4
    rows,by_seed=metrics(data,names)
    for key in data:
        equal_rows(table(root,"metrics_"+key),[q for q in rows if q["stage"]==key])
        equal_rows(table(root,"seeds_"+key),[q for q in by_seed if q["stage"]==key])
    return data,names,rows


def direct_interval(a,state,rows):
    g=np.random.default_rng(state)
    assert a.shape[:2]==(256,8)
    observed=[]
    for j in range(100):
        i=g.integers(0,256,(500,256))
        k=g.integers(0,8,(500,8))
        observed.append(a[i].mean(1)[np.arange(500)[:,None],k].mean(1))
    q=np.quantile(np.concatenate(observed),[.0125,.9875],axis=0)
    for i,v in enumerate(rows):
        np.testing.assert_allclose(q[:,i],[v["low"],v["high"]],atol=1.e-11)


def main(hashes=True):
    assert __debug__
    count=check_files(R,SRC) if hashes else 0
    lock=pinned("lock.json",R,SRC)
    training(lock)
    jobs=panel(R,lock)
    summary=score_jobs(R,jobs)
    assert summary["program"]==sha(SRC/"overview.py")
    data,names,rows=read_cells(R,PATHS)
    pairs=[]
    for s in STAGES:
        for g in ("main","stress"):
            pairs.extend(contrast(data,s,names,g))
    equal_rows(table(R,"paired"),pairs)
    gates=decide(rows,pairs)
    equal_rows(table(R,"gates"),gates)
    for s in STAGES:
        subset=[q for q in gates if q["stage"]==s]
        values=[]
        for q in subset:
            ix=names[s].index(q["metric"])
            values.append(data[s][q["left"]][:256,:,ix]-data[s][q["right"]][:256,:,ix])
        direct_interval(np.stack(values,-1),STATE[s],subset)
        assert summary["status"][s]==all(q["passed"] for q in subset)
    v={}
    for key in (*PATHS["FT10"],"reference"):
        x=np.loadtxt(R/f"tables/fine_{key}.csv",delimiter=",",skiprows=1).reshape(448,8,-1)
        assert np.isfinite(x).all()
        v[key]=x[...,3:]
    expected,_=metrics({"FT10":v},names)
    equal_rows(table(R,"refinement"),expected)
    assert correct9.render()==(R/"tables/vision_corrected.csv").read_text(encoding="utf8")
    print("PASS paired FT8, FT9, FT10",count,"files, 48 unique jobs, 24 supplemental claims, independent target intervals",summary["status"])


if __name__=="__main__":
    main()
