"""Verify held-out measurement tests from per-case statistics, without a GPU or PyTorch."""
from pathlib import Path
import sys
import numpy as np
from statistics import median

SRC=Path(__file__).resolve().parent
sys.path[0:0]=[str(SRC.parent/k) for k in ("v4_ft","v4_confirm")]
from verify4 import check_files,audit_leases,pinned,sha,read,result,table,check_queue
from cross4 import resample,DIMS

ROOT=SRC.parents[2]
R=ROOT/"results/amd_v04_sensor"
SEEDS=list(range(101,109))
NAMES=["full","gap_raw","gap_fill","gap_mark","none_raw","none_fill","none_mark"]
PAIRS=[("gap_mark","gap_fill"),("none_mark","none_fill")]+[
    (tag+"_"+key,tag+"_raw") for tag in ("gap","none") for key in ("fill","mark")]+[(k,"full") for k in NAMES[1:]]


def close(a,b):
    np.testing.assert_allclose(float(a),float(b),rtol=1.e-10,atol=1.e-12)


def training(lock):
    assert lock["parent"]==sha(R.parent/"amd_v04_window/frozen.json")
    assert sha(R/"sources.json")==sha(R.parent/"amd_v04_ft/sources.json")
    assert check_queue(R,"pilot",1)["finished"]<check_queue(R,"learn",8)["registered"]
    assert check_queue(R,"learn",8)["finished"]<lock["at"]
    pilot=result(R,"pilot","pilotMask_101")
    assert pilot["trainable"]==3776 and pilot["status"]=="PASS"
    assert len(pilot["checks"])==4 and all(r["identity"] and r["blocked"] and r["live"]>0 for r in pilot["checks"])
    assert len(lock["weights"])==16
    for s in SEEDS:
        record=result(R,"learn",f"learnMask_{s}")
        assert record["parent"]==read(R.parent/"amd_v04_window/frozen.json")["weights"][f"refit_STE_{s}.pt"]
        assert record["work_units"]==65536 and {x["name"] for x in record["models"]}=={"mark","fill"}
        for row in record["models"]:
            name=row["name"]
            assert lock["weights"][f"{name}_{s}.pt"]==row["weights"]
            assert row["graph"]==(pilot["trials"][name]["selected"]=="graph")
            assert row["steps"]==2048 and row["batch"]==16 and row["lr"]==.0005 and len(row["history"])==8
            assert row["changed"] and all(k.startswith(("bond_time.","bonds.embed.")) for k in row["changed"])
            scores=[r["dev"] for r in row["history"]]
            assert row["chosen"]==1+int(np.argmin(scores)) and row["best"]==min(scores)


def panel(root,lock,arm,version):
    inputs=read(root/"panel.json")
    start=2300000 if version==5 else 2400000
    rng=2026124200 if version==5 else 2026124300
    assert lock["starts"]==[start,start+10000] and lock["configs"]==[rng+1,rng+2] and lock["low"]==rng+3
    assert lock["seeds"]==SEEDS and lock["limit"]==1. and lock["bootstrap"]==50000 and lock["rng"]==rng+50
    assert inputs["lock"]==sha(root/"lock.json") and inputs["n"]==320 and inputs["modes"]==[[64]*4,[16]*4]
    a=check_queue(root,"new",5)
    b=check_queue(root,"score",8)
    assert lock["at"]<a["registered"]<a["finished"]<inputs["at"]<b["registered"]
    files={}
    seen=set()
    for batch in range(5):
        z=result(root,"new",f"new{arm}_{batch}")
        t=int(batch==4)
        assert z["start"]==(start+batch*64 if not t else start+10000)
        assert z["config"]==rng+t+1 and z["work_units"]==64 and z["sigma"]==.25
        seen.update(range(z["start"],z["start"]+64))
        for rec in z["files"]:
            assert rec["name"] not in files and rec["size"]>0
            files[rec["name"]]=rec["sha"]
    assert seen==set(range(start,start+256))|set(range(start+10000,start+10064))
    assert len(files)==20 and files==inputs["files"]


def costs(root,arm,names,summary):
    usage=audit_leases(root)
    assert not usage["nonzero"] and summary["violations"]==0
    count=320*8*len(names)
    assert usage["scored_rollouts"]==summary["trajectories"]==count
    assert usage["scored_substeps"]==summary["substeps"]==count*128
    entries={}
    for seed in SEEDS:
        z=result(root,"score",f"score{arm}_{seed}")
        assert z["panel"]==sha(root/"panel.json") and z["seed"]==seed and z["limit"]==1.
        assert z["work_units"]==count//8 and z["scored_steps"]==count//8*128
        for batch,v in enumerate(z["groups"]):
            assert v["batch"]==batch and set(v["paths"])==set(names)
            for k,t in v["paths"].items():
                assert t["n"]==64 and t["steps"]==128 and t["finite"] and not t["violations"]
                assert max(t["residual"])<=32*np.finfo(np.float32).eps
                entries[seed,batch,k]=t
    rows=table(root,"timings")
    assert len(rows)==len(entries)==count//64
    for v in rows:
        e=entries[int(v["seed"]),int(v["batch"]),v["name"]]
        for k in ("seconds","peak","score_s"):
            close(e[k],v[k])
    for x in table(root,"performance"):
        data=[t for (s,b,k),t in entries.items() if k==x["name"] and b<4]
        dt=[v["seconds"] for v in data]
        assert len(dt)==int(x["batches"])==32
        close(x["median"],median(dt))
        close(x["rate"],2048/sum(dt))
        close(x["peak"],max(t["peak"] for t in data))
        close(x["p95"],np.quantile(dt,.95))
    return usage


def evidence(root,names):
    data={}
    common=None
    metrics={(x["name"],x["group"]):x for x in table(root,"metrics") if x["h"]=="end"}
    for name in names:
        a=table(root,"details_"+name)
        assert len(a)==320*8
        assert [(int(x["case"]),int(x["seed"])) for x in a]==[(i,j) for i in range(320) for j in SEEDS]
        def matrix(k):
            return np.array([float(x[k]) for x in a]).reshape(320,8)
        mode=matrix("mode")
        assert np.bincount(mode[:256,0].astype(int)).tolist()==[64]*4 and np.bincount(mode[256:,0].astype(int)).tolist()==[16]*4
        aux=np.stack([mode,matrix("valid8"),matrix("valid16"),matrix("tp")+matrix("fn")],-1)
        assert (aux==aux[:,:1]).all()
        if common is None:
            common=aux
        assert np.array_equal(aux,common)
        m=np.stack([matrix(k) for k in DIMS],-1)
        assert m.shape==(320,8,6) and np.isfinite(m).all()
        data[name+"32"]=m[:256]
        for group,sl in [("nominal",slice(0,256)),("low",slice(256,320))]:
            line=metrics[name,group]
            assert int(line["n"])==len(m[sl])
            for i,col in enumerate(("pos","vel","whole_pos","whole_vel")):
                close(m[sl,:,i+2].mean(),line[col])
            for col in ("tp","fp","fn"):
                close(matrix(col)[sl].mean(),line[col])
            tp,fp,fn=(matrix(k)[sl].sum(0) for k in ("tp","fp","fn"))
            if group=="nominal":
                close(np.mean(2*tp/(2*tp+fp+fn)),line["f1"])
            else:
                assert not (tp+fn).any()
    mask=np.ones((256,4),bool)
    mask[:,1:3]=common[:256,0,1:3].astype(bool)
    return data,mask,metrics


def compare(root,lock,names,pairs,summary,version):
    data,mask,metrics=evidence(root,names)
    p=resample(data,{"32":mask},[(a+"32",b+"32") for a,b in pairs],draws=50000,rng=lock["rng"])
    stored=table(root,"paired")
    assert len(stored)==len(p)==6*len(pairs)
    for line,row in zip(stored,p):
        for k,v in row.items():
            if k in ("left","right"):
                assert v[:-2]==line[k]
            elif k=="metric":
                assert v==line[k]
            else:
                close(line[k],v)
    # Repeat the two endpoint tests using direct case and seed indices rather than counts.
    a=np.stack([data[x+"32"][:,:,2]-data[y+"32"][:,:,2] for x,y in pairs[:2]],-1)
    gen=np.random.default_rng(lock["rng"])
    draws=[]
    for _ in range(100):
        ids=gen.integers(0,256,(500,256))
        j=gen.integers(0,8,(500,8))
        batch=a[ids].mean(1)
        draws.append(batch[np.arange(500)[:,None],j].mean(1))
    intervals=np.quantile(np.concatenate(draws),[.0125,.9875],axis=0)
    assert len(summary["primary"])==2
    for i,(left,right) in enumerate(pairs[:2]):
        row=summary["primary"][i]
        assert (row["arm"],row["ref"])==(left,right)
        np.testing.assert_allclose(intervals[:,i],[row["lo"],row["hi"]],atol=1.e-12)
        wins=int((a[:,:,i].mean(0)<0).sum())
        close(row["delta"],a[:,:,i].mean())
        close(row["relative"],a[:,:,i].mean()/data[right+"32"][:,:,2].mean())
        f1=float(metrics[left,"nominal"]["f1"])-float(metrics[right,"nominal"]["f1"])
        fp=float(metrics[left,"low"]["fp"])
        vel=data[left+"32"][:,:,3].mean()/data[right+"32"][:,:,3].mean()-1
        close(row["f1_delta"],f1)
        close(row["low_fp"],fp)
        if version==6:
            close(row["velocity"],vel)
        expected=intervals[1,i]<0 and wins>=6 and f1>=0 and fp==0 and (version==5 or vel<=.02)
        assert row["wins"]==wins and bool(expected)==row["accepted"]


def run(root,src,names,pairs,train,version,arm,hashes):
    assert __debug__
    count=check_files(root,src) if hashes else 0
    lock=pinned("lock.json",root,src)
    assert lock["methods"]==names
    train(lock)
    panel(root,lock,arm,version)
    summary=read(root/"tables/summary.json")
    assert summary["stage"]==lock["stage"]==f"FT{version}"
    assert summary["lock"]==sha(root/"lock.json") and summary["panel"]==sha(root/"panel.json")
    assert summary["program"]==sha(src/("summary_sensor.py" if version==5 else "summary_motion.py"))
    costs(root,arm,names,summary)
    compare(root,lock,names,pairs,summary,version)
    print("PASS",lock["stage"],count,"files,",summary["trajectories"],"runs, bootstraps and F1 checked,",
          [x["accepted"] for x in summary["primary"]])


def main(hashes=True):
    run(R,SRC,NAMES,PAIRS,training,5,"Mask",hashes)


if __name__=="__main__":
    main()
