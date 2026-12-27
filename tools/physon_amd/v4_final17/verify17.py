"""Rebuild the registered FT15–17 and FT15R–17R gates offline from per-family records."""
from pathlib import Path
import sys
import os
import argparse
import csv
import hashlib
import json
import zipfile
from statistics import mean
import numpy as np

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
NAMES=("field","fieldkit","confirm17","final17")
DIRS={s:ROOT/"results"/("amd_v04_"+s) for s in NAMES}
CODE={s:SRC.parent/("v4_"+s) for s in NAMES}
D,E,J,Q=DIRS.values()
sys.path[:0]=[str(CODE[s]) for s in ("confirm17","field")]+[str(SRC.parent/("v4_"+s)) for s in ("ft","fusekit")]
from verify4 import read,sha,pinned,check_queue,table,check_files,result
from verify_kit14 import accounting
import plan17,paired17,design17,statistics17,policy17

PRIMARY="e3c39c575fa8527e48e970d8a21b93937c6a523b6f60d9b4a12fb7474d6b462f"
CONFIRM="9135b80b9fb79a205abd8f061a069ba79c5dafff52e93ce8a22aebc2c2fa48f4"
PANEL=("6663be49229ab6fa4e0a978fa42b41ebf2f4240700209a07c06732bbb634a97b",
       "f1f882cb10859f6ca657116f3bbaf8d6522bf7c7c3289d04dbc74731e40ecea0")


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


def setup(r,src,plan,repeat):
    lock=pinned("lock.json",r,src)
    assert sha(r/"lock.json")==[PRIMARY,CONFIRM][repeat]
    assert lock["strategy"]==sha(r/"strategy.json")
    assert lock["seeds"]==list(plan.SEEDS) and lock["draws"]==50000
    assert lock["random"]=={str(k):v for k,v in plan.RNG.items()}
    assert json.loads(json.dumps(plan.ARMS))==lock["arms"] and json.loads(json.dumps(plan.SOURCES))==lock["sources"]
    phases=({"init":1,"cache":65,"pilot":2,"fit":16,"tune":2,"test":4} if repeat else
            {"base":3,"init":3,"cache":98,"pilot":3,"fit":24,"tune0":3,"tune":46,"budget":16,"test-r1":2,"speed":2})
    records=read(r/"strategy.json")
    train={}
    checkpoints={}
    for phase,num in phases.items():
        q=check_queue(r,phase,num)
        assert q["registered"]<q["finished"]<lock["at"]
        for j in q["jobs"]:
            z=result(r,phase,j["name"])
            if phase in ("init","cache"):
                assert z["source"] in ("fit","dev")
                train[z["name"]]=z["sha"]
            if phase=="fit":
                for ref in z["models"].values():
                    assert ref["best"]==min(row[1] for row in ref["loss"])==ref["loss"][ref["choice"]-1][1]
                    assert len(ref["loss"])==ref["epochs"]
                    checkpoints[ref["name"]]=ref["sha"]
            if phase in ("tune","budget","tune0"):
                assert z["source"]=="cal"
    assert checkpoints==records["weights"]==lock["weights"] and len(set(checkpoints.values()))==(16 if repeat else 48)
    assert train==records["features"] and len(train)==(66 if repeat else 101)
    if repeat:
        assert lock["parent"]==PRIMARY and lock["policy"]==records["policy"]
        assert lock["policy"]["17"]==[2.,.71,1.,0.] and lock["policy"]["coarse"]==read(D/"price.json")["settings"]
        x=[result(r,"tune",f"tune16_{i}") for i in (0,1)]
        best,_=policy17.choose16(x)
        cost=np.mean([v["rms"] for z in x for v in z["rows"]],0)
        assert best==lock["policy"]["enhanced"] and records["rms_grid"][int(cost.argmin())]==lock["policy"]["rms"]
        for s in (16,17):
            for seed in (101,102):
                row=result(r,"test",f"test{s}_{seed}")
                assert row["audit"]["equal"] and row["status"]=="PASS" and row["source"]=="dev"
                assert row["strategy"]==lock["strategy"]
    else:
        old=read(r/"test/queue.json")
        assert sorted(j["name"] for j in old["jobs"] if j["status"]=="failed")==["test15_101","test15_102"]
        for s in (15,16,17):
            for seed in (101,102):
                row=result(r,"test-r1" if s==15 else "test",f"test{s}_{seed}")
                assert row["status"]=="PASS" and row["source"]=="dev" and row["price"]==lock["price"]
        for s in (16,17):
            x=result(r,"speed",f"speed{s}_101")
            assert x["enable"] and lock["policy"]["share"+str(s)]
            assert all(z["equal"] if s==16 else all(z["matched"].values()) for z in x["rows"])
        for s,fn in [(15,policy17.choose15),(16,policy17.choose16),(17,policy17.choose17)]:
            x=[result(r,"tune" if i else "tune0",f"tune{s}_{i}") for i in range(policy17.LENGTHS[s])]
            best,_=fn(x)
            assert best==records["settings"][str(s)]
        price=read(r/"price.json")
        assert sha(r/"price.json")==lock["price"] and price["split"]=="cal"
        assert price["index"]==min(price["penalty"])[-1]
        assert price["settings"]==lock["policy"]["17"]==[3.,.7,1.,0.]
        assert price["reference"]==lock["strategy"]
        assert lock["parents"]==[sha(r.parent/("amd_v04_"+k)/"lock.json") for k in ("fusion","refine")]+[
                       read(r.parent/"amd_v04_close14/package.json")["sha"]]
    panel=read(r/"panel.json")
    assert panel["lock"]==sha(r/"lock.json") and sha(r/"panel.json")==PANEL[repeat]
    q=check_queue(r,"new",sum(len(t) for t in plan.SOURCES.values()))
    s=check_queue(r,"score",64)
    assert lock["at"]<q["registered"]<q["finished"]<panel["at"]<s["registered"]
    files={"work/"+k:h for k,h in train.items()}
    files.update({"models/"+k:h for k,h in checkpoints.items()})
    for a,nodes in plan.SOURCES.items():
        for i,(group,offset) in enumerate(nodes):
            z=result(r,"new",f"new{a}_{i}")
            assert (z["stage"],z["group"],z["start"])==(a,group,offset)
            assert panel["files"][z["file"]["name"]]==z["file"]
            files["data/"+z["file"]["name"]]=z["file"]["sha"]
            if a==16:
                assert z["twins"] and z["nondestructive"] and z["probe_residual"]<2.e-5
    summary=read(r/"tables/summary.json")
    assert summary["independent"]==panel["independent"] and not summary["violations"]
    assert summary["panel"]==PANEL[repeat] and summary["lock"]==panel["lock"]
    assert summary["program"]==sha(src/("report_r17.py" if repeat else "report17.py"))
    assert len(s["jobs"])==len(plan.jobs("score"))
    count=steps=saved=0
    seen=set()
    for job in s["jobs"]:
        a=int(job["arm"][-2:])
        i=job["seed"]
        z=result(r,"score",job["name"])
        seed,ids=plan.assignment(a,i)
        assert (z["stage"],z["index"],z["seed"],z["blocks"])==(a,i,seed,list(ids))
        assert z["panel"]==summary["panel"] and len(ids)==len(z["logs"])
        count+=z["work_units"]
        steps+=z["scored_steps"]
        saved+=z["saved_steps"]
        files["stats/"+z["name"]]=z["sha"]
        for no,u in zip(ids,z["logs"]):
            assert u["input_hash"]==result(r,"new",f"new{a}_{no}")["source"]
            assert (a,seed,no) not in seen
            seen.add((a,seed,no))
            assert all(c.get("finite",True) and not c.get("violations",0) for c in u["paths"].values())
    assert len(seen)==len(panel["files"])*8
    assert (count,steps,saved)==(summary["trajectories"],summary["substeps"],summary["saved_steps"])
    assert (count,steps)==[(193536,25001984),(124928,17104896)][repeat]
    assert (count,steps)==tuple(read(r/"account/usage.json")[k] for k in ("scored_rollouts","scored_substeps"))
    inv=read(r/"tables/inventory.json")
    assert inv["files"]==files and inv["program"]==summary["program"] and inv["panel"]==PANEL[repeat]
    return (count,steps,saved)


def cells(r,stage,repeat,plan,sections):
    n=design17.LIMITS[stage][-1] if repeat else 448
    name0=None
    layout=None
    data={}
    for k in plan.ARMS[stage]:
        parts=[]
        for index,suffix in enumerate((range(3 if stage==17 else 2) if repeat else ("primary","controls"))):
            f=r/"tables"/f"{'R' if repeat else 'FT'}{stage}_{k}_{suffix}.csv"
            with f.open(encoding="utf8") as stream:
                names=stream.readline().strip().split(",")
            if name0 is None:
                name0=names
            assert names==name0 and names[:3]==["scene","seed","layout"]
            a=np.loadtxt(f,delimiter=",",skiprows=1)
            assert a.shape==(min(n-256*index,256)*8,len(names))
            parts.append(a)
        x=np.concatenate(parts).reshape(n,8,-1)
        assert np.isfinite(x).all()
        assert (x[:,:,0]==np.arange(n)[:,None]).all() and (x[:,:,1]==np.array(plan.SEEDS)[None]).all()
        assert (x[:,:,2]==x[:,:1,2]).all()
        if layout is None:
            layout=x[:,0,2].astype(int)
        assert np.array_equal(layout,x[:,0,2])
        data[k]=x[:,:,3:]
    assert layout.min()>=0
    for g,(a,b) in sections.items():
        assert np.bincount(layout[a:b],minlength=6).tolist()==([0]*4+[64,64] if g=="stress" and stage!=17 else [(b-a)//4]*4+[0,0])
    return names[3:],data,layout


def physics(stage,key,names,z):
    pick=lambda k:z[...,names.index(k)]
    if stage==17:
        assert max(abs(pick(k)).max() for k in ("closure","kin_closure"))<=2.e-6
        np.testing.assert_allclose(pick("drag255"),pick("earlier")+pick("later"),rtol=1.e-5,atol=1.e-5)
        np.testing.assert_allclose(pick("leakage"),pick("old_impulse")+pick("new_impulse"),rtol=2.e-6,atol=2.e-4)
        return
    np.testing.assert_array_equal(pick("tp")+pick("fn"),pick("true_events"))
    np.testing.assert_array_equal(pick("tp")+pick("fp"),pick("events"))
    if stage==16:
        assert (pick("etp")+pick("efn")==pick("missing")).all()
        assert (pick("etp")+pick("efp")==pick("predicted")).all()
        assert all((pick(k)>=0).all() and (pick(k)<=1.).all() for k in ("missing_mse","mse","covered","ap"))


def audit(r,src,plan,method,repeat):
    actual=setup(r,src,plan,repeat)
    print("Pinned",r.name,actual,flush=True)
    decisions=[]
    comparisons=[]
    axes=table(r,"trajectory")
    for stage in plan.ARMS:
        controls=method.splits(stage) if repeat else plan.SECTIONS
        names,data,layout=cells(r,stage,repeat,plan,controls)
        rows=[]
        seeds=[]
        for k,z in data.items():
            physics(stage,k,names,z)
            for g,(a,b) in controls.items():
                row=method.mean_stats(stage,g,k,z[a:b],names)
                rows.append(row)
                for i,seed in enumerate(plan.SEEDS):
                    seeds.append(dict(seed=seed,**method.mean_stats(stage,g,k,z[a:b,i:i+1],names)))
                # A second computation pools true and predicted counts within each seed first.
                sums=lambda key:z[a:b,:,names.index(key)].sum(0)
                for label,t,u,v in (("f1","tp","fp","fn"),("missing_f1","etp","efp","efn"),
                                   ("future_f1","ft","ff","fm")):
                    if t in names:
                        den=2*sums(t)+sums(u)+sums(v)
                        if (den>0).all():
                            same(row[label],(2*sums(t)/den).mean())
                series=[t for t in axes if int(t["stage"])==stage and t["path"]==k and t["group"]==g]
                if repeat and stage==17:
                    assert len(series)==64
                    same(row["support_cost"],mean(float(t["lost"]) for t in series))
                    for field,label in (("old_impulse","before"),("new_impulse","after")):
                        same(row[field],sum(float(t[label]) for t in series)*.03)
                elif repeat and stage==15:
                    same(row["shape"],mean(float(t["shape"]) for t in series[25:]))
                else:
                    assert len(series)==(33 if stage==17 else 41)
                    same(row["pos"],float(series[-1]["pos"]))
        prefix=("R" if repeat else "FT")+str(stage)
        compare(table(r,"metrics_"+prefix),rows)
        compare(table(r,"seeds_"+prefix),seeds)
        if repeat and stage==16:
            assert method.replacement(rows)==read(r/"tables/summary.json")["replacement"]
        pairs=method.contrast(stage,"main",data,names)+method.contrast(stage,"stress",data,names)
        gates=method.decide(stage,rows,pairs)
        assert len(gates)==2
        decisions+=gates
        comparisons+=pairs
        print("Reconstructed",prefix,len(data),"paths",len(pairs),"contrasts",[(x["left"],x["passed"]) for x in gates],flush=True)
    compare(table(r,"paired"),comparisons)
    compare(table(r,"gates"),decisions)
    return actual

def verify_package(root,source,repeat,archive=None):
    p=read(root/"package.json")
    sample=read(root/"examples.json")
    stamp=p["meta"]
    parent=J if repeat else D
    manifest="replication.json" if repeat else "index.json"
    paths={}
    assert stamp["lock"]==sha(parent/"lock.json") and sample["package"]==p["sha"]
    assert p["program"]==sha(source/("assemble17.py" if repeat else "package17.py"))
    assert sample["script"]==sha(source/("followup17.py" if repeat else "replays17.py"))
    assert len(stamp["files"])==(560 if repeat else 519)
    assert sum(name.endswith(".pt") for name in stamp["files"])==(184 if repeat else 168)
    for k,h in read(parent/"lock.json")["weights"].items():
        assert stamp["files"]["weights/"+k]==h
    if repeat:
        old=read(E/"package.json")
        assert stamp["parent"]==old["sha"] and stamp["files"]["index.json"]==old["manifest"]
        assert all(stamp["files"][k]==v for k,v in old["meta"]["files"].items())
        assert stamp["files"]["model/trust17.py"]==sha(CODE["confirm17"]/"trust17.py")
        assert stamp["policy"]==read(J/"lock.json")["policy"]
    else:
        for key in ("local15","matter16","inverse16","support17","probe16"):
            assert stamp["files"][f"model/{key}.py"]==sha(CODE["field"]/(key+".py"))
    check_queue(root,"qa",3)
    routes=0
    for i in (15,16,17):
        q=result(root,"qa",f"kit{i}_101")
        assert q["isolated"] and q["n"]==64 and q["source"]=="dev" and q["package"]==p["sha"]
        assert all(t and all(t.values()) for t in q["fields"].values())
        assert q["script"]==sha(source/"downstream.py")
        assert q["runner"]==sha(source/("isolated_r17.py" if repeat else "isolated17.py"))
        routes+=len(q["fields"])
        for key,h in q["examples"].items():
            assert key not in paths and sample["files"][key]==h
            paths[key]=h
    assert (routes,len(paths),len(sample["files"]))==[(19,33,37),(16,16,18)][repeat]
    assert all(sample["files"][k]==h for k,h in p["sample"]["references"].items())
    if archive is not None:
        # Hash every ZIP member independently and reject unlisted, duplicate or unsafe paths.
        for record,folder,files in ((p,"physon-confirm" if repeat else "physon-field",dict(stamp["files"],**{manifest:p["manifest"]})),
                                     (sample,"followup" if repeat else "replays",sample["files"])):
            f=archive/record["name"]
            assert f.stat().st_size==record["size"] and sha(f)==record["sha"]
            with zipfile.ZipFile(f) as z:
                assert len(z.infolist())==len(files)
                assert set(z.namelist())=={folder+"/"+k for k in files}
                for key,h in files.items():
                    assert ".." not in key and not Path(key).is_absolute()
                    data=z.read(folder+"/"+key)
                    assert hashlib.sha256(data).hexdigest()==h
                    if key==manifest:
                        assert json.loads(data)==stamp
    print("Verified",p["name"],routes,"isolated paths",len(sample["files"]),"demonstration files",flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Optional directory with all four unpublished archives")
    args=parser.parse_args()
    files=sum(check_files(DIRS[k],CODE[k]) for k in NAMES)
    usage=accounting(list(DIRS.items()))
    assert usage["nonzero"]==2
    first=audit(D,CODE["field"],plan17,paired17,False)
    second=audit(J,CODE["confirm17"],design17,statistics17,True)
    for folder,variants,sums,off,max_ulp in ((D,20,71680,409,5),(J,8,45056,208,4)):
        rounding=table(folder,"reduction")
        assert len(rounding)==variants and sum(int(q["n"]) for q in rounding)==sums
        assert sum(int(q["outside_old"]) for q in rounding)==off
        assert max(float(q["ulps"]) for q in rounding)==max_ulp
    verify_package(E,CODE["fieldkit"],False,args.archive)
    verify_package(Q,CODE["final17"],True,args.archive)
    cpu=read(Q/"portable.json")
    assert cpu["source"]=="demo" and cpu["device"]=="cpu" and cpu["script"]==sha(SRC/"portable17.py")
    assert cpu["package"]==read(Q/"package.json")["sha"]
    assert [x["seed"] for x in cpu["rows"]]==list(design17.SEEDS)
    assert all(x["new_heads"]==8 and not x["violations"] and x["elapsed_s"]>0 and x["nodes"]==36 and
               x["links"]==227 and x["quiet"]<.5<=x["flex"] for x in cpu["rows"])
    print("Verified",files,"manifest entries",usage["leases"],"leases",round(usage["hours"],6),"GPU hours",
          "executed rollouts, steps, saved steps",tuple(a+b for a,b in zip(first,second)))


if __name__=="__main__":
    main()
