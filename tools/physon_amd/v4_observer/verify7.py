"""Independent NumPy audit of FT7 observer provenance, metrics, costs and inference."""
from pathlib import Path
import csv
import sys
from collections import Counter
from statistics import mean,median
import numpy as np

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
R=ROOT/"results/amd_v04_observer"
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import check_files,pinned,sha,read,check_queue,table,result,audit_leases
from statistics7 import (INDEX,COLS,PACK,TAGS,PARENTS,CONDITIONS,contrast,decisions,
                         SPLITS,PAIRS,average,event_metrics,packet_metrics)

SEEDS=list(range(101,109))


def close(a,b):
    if b is None:
        assert a is None or a==""
    elif isinstance(b,(str,bool)):
        assert str(a)==str(b),(a,b)
    else:
        assert np.isclose(float(a),float(b),rtol=2.e-9,atol=2.e-12),(a,b)


def compare(a,b):
    for k,v in b.items():
        close(a[k],v)


def verify_selection():
    assert len(read(R/"prepared.json")["files"])==40
    assert read(R/"prepared.json")["script"]==sha(SRC/"inputs7.py")
    assert sha(R/"sources.json")==sha(R.parent/"amd_v04_ft/sources.json")
    assert not any("test_" in k for k in read(R/"sources.json")["raw"])
    fail=read(R/"speed/queue.json")
    assert fail["jobs"][0]["error"]=="ValueError" and any(fail["codes"].values())
    check_queue(R,"speed-r1",1)
    q=result(R,"speed-r1","pilot7_101")
    assert q["prior"] and q["unique"]==64 and len(q["bench"])==4 and q["use_fast"]
    for t in q["bench"]:
        assert all(t["match"]["fields"].values()) and t["match"]["equal"]
        assert t["fast"]["seconds"]<t["standard"]["seconds"] and t["fast"]["n"]==64
    check_queue(R,"gain",16)
    check_queue(R,"profile",1)
    profile=result(R,"profile","profile7_101")
    assert profile["sizes"]==dict(memory=4485,instant=4485,motion=18132)
    assert all(v>0 for v in profile["grads"].values())
    fastest=max(profile["trials"],key=lambda q:q[q["selected"]]["rate"])
    assert profile["setting"]=={"batch":fastest["eager"]["batch"],"graph":fastest["selected"]=="graph"}
    for a in profile["trials"]:
        e,g=a["eager"],a["graph"]
        assert e["examples"]==g["examples"]==192
        assert (g["rate"]/e["rate"]>1.02 and g["mean_loss_relative_difference"]<.03)==(a["selected"]=="graph")
    train=check_queue(R,"train",16)
    retry=check_queue(R,"tune-r1",9)
    first=read(R/"tune/queue.json")
    assert Counter(x["status"] for x in first["jobs"])==dict(done=7,failed=8,pending=1)
    assert {x["name"] for x in retry["jobs"]}=={x["name"] for x in first["jobs"] if x["status"]!="done"}
    fusion=read(R/"fusion.json")
    assert train["finished"]<first["registered"]<first["finished"]<retry["registered"]<retry["finished"]<fusion["at"]
    assert read(R/"gain.json")["at"]<train["registered"]
    q=read(R/"lock.json")
    for prior,folder,name,prefix in (("FT2","window","frozen.json","refit_STE"),("FT6","motion","lock.json","all_ste")):
        older=read(R.parent/("amd_v04_"+folder)/name)
        for s in SEEDS:
            t=result(R,"train",f"train{prior}_{s}")
            assert q["prior"][prior][str(s)]==t["parent"]==older["weights"][f"{prefix}_{s}.pt"]
            assert q["weights"][f"{prior}_{s}.pt"]==t["hash"]
            assert t["work_units"]==12*1024 and t["config"]==profile["setting"]
            assert t["fit"]["scenes"]==512 and t["dev"]["scenes"]==64
            assert t["epochs"]==len(t["trace"])==12 and t["lr"]==.0015
            assert all(x>0 for x in t["change"].values())
            losses=[v["dev"] for v in t["trace"]]
            assert np.argmin(losses)+1==t["choice"] and min(losses)==t["best"]
        for is_mix in (False,True):
            phase="tune" if is_mix else "gain"
            expected=(fusion if is_mix else read(R/"gain.json"))["values"][prior]
            scores=[]
            configs=[]
            for i in range(8):
                key=f"{phase}{prior}_{i}"
                folder=fusion["mapping"][key] if is_mix else "gain"
                t=result(R,folder,key)
                assert t["group"]=="cal" and t["index"]==i and t["prior"]==prior
                assert len(t["rows"])==(8 if is_mix else 4)
                for v in t["rows"]:
                    assert v["seed"] in (101,102) and v["mode"] in CONDITIONS
                    score=.45*v["end"]/.018+.25*v["vel"]/.014+.15*v["window"]/.012+.15*(1.-v["f1"])
                    close(v["objective"],score)
                scores.append(mean(x["objective"] for x in t["rows"]))
                configs.append(t["config"])
            np.testing.assert_allclose(scores,expected["scores"])
            i=int(np.argmin(scores))
            assert i==expected["index"] and configs[i]==expected["config"]
            if is_mix:
                assert configs[i]==q["policies"][prior]
    probe=check_queue(R,"guard",2)
    assert fusion["at"]<probe["registered"]<probe["finished"]<q["at"]
    for s in SEEDS[:2]:
        t=result(R,"guard",f"guard7_{s}")
        assert t["source"]=="dev" and t["status"]=="PASS"
        for p in t["paths"].values():
            g=p["guard"]
            assert p["parity"]["equal"] and all(g[k] for k in ("cut_force_zero","empty_equal","hidden_blocked","silent_static","compared_live"))
            assert g["invalid_rejected"]==5 and g["memory_effect"]>0 and min(g["sensitivity"].values())>0


def panel(root,src,subject,groups,starts,randoms,sensors):
    lock=pinned("lock.json",root,src)
    assert lock["seeds"]==SEEDS and lock["stage"]==subject
    sizes=[b-a for a,b in groups.values()]
    files=read(root/"panel.json")
    assert files["lock"]==sha(root/"lock.json")
    new=check_queue(root,"new",sum(sizes)//64)
    count=32 if subject!="FT7C" else 16
    score=check_queue(root,"score",count)
    assert lock["at"]<new["registered"]<new["finished"]<files["at"]<score["registered"]
    names={}
    used=set()
    for g,(a,b) in groups.items():
        modes=np.zeros(4,int)
        for j in range(a//64,b//64):
            t=result(root,"new",f"new{subject[-1]}_{j}")
            i=list(groups).index(g)
            assert t["group"]==g and t["start"]==starts[i]+j*64-a
            assert t["sensor"]==sensors[i] and t["config"]==randoms[i]
            modes+=t["modes"]
            used.update(range(t["start"],t["start"]+64))
            for f in t["files"]:
                assert f["name"] not in names and f["size"]>0
                names[f["name"]]=f
        assert modes.tolist()==[(b-a)//4]*4
    assert names==files["files"] and len(used)==len(names)*16==sum(sizes)
    return lock


def cells(root,parents,tags,groups):
    total=max(b for a,b in groups.values())
    data={}
    rows=table(root,"metrics")
    index={(q["prior"],q["tag"],q["group"]):q for q in rows}
    seeds={(q["prior"],q["tag"],q["group"],int(q["seed"])):q for q in table(root,"seeds")}
    common=None
    for parent in parents:
        data[parent]={}
        for tag in tags:
            key=root/f"tables/cells_{parent}_{tag}.csv"
            assert key.open(encoding="utf8").readline().strip().split(",")==["scene","mode","seed",*COLS]
            x=np.loadtxt(key,delimiter=",",skiprows=1).reshape(total,8,len(COLS)+3)
            assert np.isfinite(x).all() and (x[...,0]==np.arange(total)[:,None]).all()
            assert (x[...,2]==np.arange(101,109)).all()
            obs=x[...,3:]
            truth=x[:,:,[1,3+INDEX["future_true"]]]
            if common is None:
                common=truth
            assert np.array_equal(common,truth) and (truth==truth[:,:1]).all()
            def col(k):
                return obs[:,:,INDEX[k]]
            assert np.array_equal(col("future_true"),col("tp")+col("fn"))
            assert np.array_equal(col("future_pred"),col("tp")+col("fp"))
            assert np.array_equal(col("all_tp")+col("all_fp"),col("physical")+col("direct")+col("inferred"))
            if not tag.startswith("XB"):
                assert not col("direct").any()
            if tag=="OPEN" or tag.endswith(("_K","_N","_C")):
                assert not col("inferred").any()
            data[parent][tag]=obs
            for group,(a,b) in groups.items():
                assert np.bincount(x[a:b,0,1].astype(int)).tolist()==[(b-a)//4]*4
                part=obs[a:b]
                scores=[event_metrics(part[:,j]) for j in range(8)]
                for j,row in enumerate(scores):
                    compare(seeds[parent,tag,group,101+j],row)
                avg=average(scores)
                line=index[parent,tag,group]
                compare(line,avg)
                if group=="main":
                    tp,fp,fn=(col(k)[a:b].sum(0) for k in ("tp","fp","fn"))
                    close(line["f1"],np.mean((2*tp)/(2*tp+fp+fn)))
                if group=="low":
                    assert not col("future_true")[a:b].any()
    return data,[dict(q,f1=float(q["f1"]) if q["f1"] else None,all_fp=float(q["all_fp"])) for q in rows]

def verify_pairs(actual,expected):
    assert len(actual)==len(expected)
    for a,e in zip(actual,expected):
        compare(a,e)


def direct_intervals(matrix,rng,rows):
    # Independent sampling algorithm. Each scene and seed is selected explicitly.
    g=np.random.default_rng(rng)
    draws=[]
    n,s,_=matrix.shape
    for _ in range(100):
        a=g.integers(0,n,(500,n))
        b=g.integers(0,s,(500,s))
        draws.append(matrix[a].mean(1)[np.arange(500)[:,None],b].mean(1))
    table=np.concatenate(draws)
    for i,r in enumerate(rows):
        t=(100-float(r["ci"]))/200
        np.testing.assert_allclose(np.quantile(table[:,i],[t,1.-t]),[r["lo"],r["hi"]],atol=2.e-12)


def physical(root,summary,check,parents,tags,splits,variant):
    usage=audit_leases(root)
    assert summary["trajectories"]==usage["scored_rollouts"]==len(parents)*len(tags)*8*sum(b-a for a,b in splits.values())
    assert summary["substeps"]==usage["scored_substeps"]==128*summary["trajectories"]
    assert not summary["violations"] and not summary["astra_calls"]
    assert summary["lock"]==sha(root/"lock.json") and summary["panel"]==sha(root/"panel.json")
    refs={}
    tasks=read(root/"score/queue.json")["jobs"]
    for job in tasks:
        rec=result(root,"score",job["name"])
        assert rec["panel"]==summary["panel"] and len(rec["score_hash"])==64
        assert rec["scored_steps"]==rec["work_units"]*128
        assert len(rec["logs"])*len(tags)*64==rec["work_units"]
        for g in rec["logs"]:
            assert sorted(g["order"])==sorted(tags)
            for tag,d in g["paths"].items():
                k=(rec["parent"],rec["seed"],g["batch"],tag)
                assert k not in refs and d["n"]==64 and d["finite"] and not any(d["violations"])
                assert max(d["residual"])<=32*np.finfo(np.float32).eps
                refs[k]=d
    t=table(root,"timing")
    assert len(t)==len(refs)==summary["trajectories"]//64
    for r in t:
        d=refs[r["prior"],int(r["seed"]),int(r["batch"]),r["tag"]]
        for k in ("seconds","gpu_ms","peak"):
            close(r[k],d[k])
        for j,k in enumerate(("force","torque","momentum")):
            close(r[k],d["residual"][j])
    for k in ("force","torque","momentum"):
        close(summary["residual"][k],max(float(r[k]) for r in t))
    perf=table(root,"performance")
    matched={}
    for r in perf:
        v=[j for j in t if j["tag"]==r["tag"] and r["prior"]==j["prior"] and j["group"]=="main"]
        dt=[float(x["seconds"]) for x in v]
        assert len(dt)==(64 if variant=="FT7D" else 32)
        m,high=median(dt),max(float(x["peak"]) for x in v)
        matched[r["prior"],r["tag"]]=m,high
        close(r["median"],m)
        close(r["peak"],high)
        close(r["p95"],np.quantile(dt,.95))
        close(r["throughput"],64*len(dt)/sum(dt))
        ref="OPEN" if variant in ("FT7","FT7D") else r["tag"].split("_")[0]+"_K"
        s,b=matched[r["prior"],ref]
        close(r["time_ratio"] if variant in ("FT7","FT7D") else r["vs_k"],m/s)
        close(r["memory_ratio"],high/b)
        if "passed" in r:
            close(r["passed"],m<=2*s and high<=2*b)
    return usage


def main(hashes=True):
    assert __debug__
    count=check_files(R,SRC) if hashes else 0
    verify_selection()
    q=panel(R,SRC,"FT7",SPLITS,[2500000,2510000,2520000],[2026127101,2026127102,2026127103],[2026127121,2026127122,2026127123])
    assert q["paths"]==list(TAGS) and q["comparisons"]==list(map(list,PAIRS))
    assert q["boot"]==50000 and q["rng"]==2026127150 and q["frames"]==[36,40,44,48]
    for key,h in q["refs"].items():
        assert sha(R/key)==h
    summary=read(R/"tables/summary.json")
    assert sha(SRC/"summary7.py")==summary["program"]
    usage=physical(R,summary,q,PARENTS,TAGS,SPLITS,"FT7")
    assert usage["nonzero"]==9
    data,rows=cells(R,PARENTS,TAGS,SPLITS)
    expected=[]
    for group in ("main","stress"):
        a,b=SPLITS[group]
        values={p:{k:x[a:b] for k,x in z.items()} for p,z in data.items()}
        result_set=contrast(values,random=q["rng"]+int(group=="stress"))
        expected.extend(dict(group=group,**r) for r in result_set)
    verify_pairs(table(R,"paired"),expected)
    gates=decisions([r for r in expected if r["group"]=="main"],rows)
    verify_pairs(table(R,"gates"),gates)
    direct_intervals(np.stack([data[v["prior"]][v["mode"]+"_M"][:256,:,0]-
                              data[v["prior"]][v["mode"]+"_"+v["ref"]][:256,:,0] for v in gates],-1),q["rng"],gates)
    for item in summary["summary"]:
        p,mode=item["prior"],item["mode"]
        g={r["ref"]:r["passed"] for r in gates if r["prior"]==p and r["mode"]==mode}
        assert (g["K"] and g["N"])==item["quality"] and g["I"]==item["memory"]
        assert item["cost"]==(next(r["passed"] for r in table(R,"performance") if r["prior"]==p and r["tag"]==mode+"_M")=="True")
        assert item["complete"]==(item["quality"] and item["memory"] and item["cost"])
    packets=table(R,"events")
    per_seed=table(R,"event_seeds")
    grouped={}
    for row in per_seed:
        key=tuple(row[k] for k in ("prior","tag","group","frame"))
        grouped.setdefault(key,[]).append(row)
    for row in packets:
        key=tuple(row[k] for k in ("prior","tag","group","frame"))
        assert len(grouped[key])==8
        for col in PACK:
            arr=[float(r[col]) for r in grouped[key] if r[col]]
            close(row[col],mean(arr) if arr else None)
        assert 0<=float(row["cov_k"])<=1 and 0<=float(row["cov_c"])<=1
    print("PASS FT7",count,"files, paired gates, uncertainty summaries, costs and",summary["trajectories"],"rollouts")


if __name__=="__main__":
    main()
