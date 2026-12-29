"""Derive accounting, validation curves and unscored contract checks from the private receipt archive."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import json,hashlib,tarfile,csv,statistics
import analyze24 as a
import numpy as np

digest=lambda buf:hashlib.sha256(buf).hexdigest()


def checked_zip(z,folder=""):
    assert z.testzip() is None
    names=z.namelist()
    inventory=json.loads(z.read(folder+"inventory.json"))
    assert len(names)==len(set(names))==len(inventory)+1
    assert set(names)=={folder+"inventory.json",*(folder+k for k in inventory)}
    for name,expected in inventory.items():
        assert ".." not in Path(name).parts and not Path(name).is_absolute()
        assert digest(z.read(folder+name))==expected,name
    return inventory


def accounting(z):
    read=lambda p:json.loads(z.read(p))
    entries=sorted(p for p in z.namelist() if p.endswith("/plan.json"))
    queues={}
    jobs={}
    snapshot={}
    for name in sorted(p for p in z.namelist() if p.startswith("source/e-") and p.endswith(".tgz")):
        raw=z.read(name)
        with tarfile.open(fileobj=BytesIO(raw),mode="r:gz") as t:
            manifest=t.extractfile("manifest.json").read()
            rev=digest(manifest)[:16]
            assert name==f"source/e-{rev}.tgz"
            members=json.loads(manifest)
            for k,v in members.items():
                assert digest(t.extractfile(k).read())==v
            snapshot[rev]=dict(file=name,sha=digest(raw),source=digest(manifest),files=members)
    for name in entries:
        root=name[:-9]
        tag=root.split("/")[1]
        plan=read(name)
        done=read(root+"done.json")
        assert plan["version"] in snapshot and done["tasks"]==len(plan["tasks"])
        devices={}
        batches=[]
        for idx in done["completed"]:
            row=read(root+f"ok-{idx:04d}.json")
            assert row["index"]==idx and row["item"]==plan["tasks"][idx]
            batches.append(row)
        assert len({b["index"] for b in batches})==len(batches)
        for device,state in zip(plan["devices"],done["status"],strict=True):
            d=root+f"gpu-{device}/"
            hold=read(d+"lease.json")
            checks=hold.pop("checks")
            assert hold["device"]==device and hold["status"]==state
            assert all("uuid" not in r for r in checks)
            if state=="success":
                assert len(checks)==3 and all(not r["process"] and not r["booked"] and not r["util"] and r["used"]<=8 for r in checks)
                assert hold["rc"]==0 and hold["released"]>=hold["end"]>=hold["start"]>=hold["probe"]
                tasks=[b for b in batches if b["device"]==device]
                assert all(hold["start"]<=b["start"]<b["end"]<=hold["end"] for b in tasks)
                samples=list(csv.reader(z.read(d+"monitor.csv").decode().splitlines()))
                assert samples and all(len(v)==5 and int(v[1])==device for v in samples)
                mem,util,power=zip(*[list(map(float,v[2:])) for v in samples])
                hold.update(samples=len(samples),used_peak=max(mem),mean_util=round(statistics.mean(util),3),
                            mean_power=round(statistics.mean(power),3),tasks=len(tasks),
                            allocated_peak=max((b["peak"] for b in tasks),default=0.),
                            work_seconds=sum(b["seconds"] for b in tasks))
            else:
                assert state in ("busy","no_work","locked") and "start" not in hold
            devices[str(device)]={**hold,"checks":len(checks)}
        if not done["ok"]:
            assert not batches and all(s in ("busy","locked") for s in done["status"])
        assert sum(s.get("tasks",0) for s in devices.values())==len(batches)
        seconds=sum(d["end"]-d["start"] for d in devices.values() if "start" in d)
        queues[tag]=dict(version=plan["version"],devices=devices,elapsed=done["end"]-plan["start"],
                         planned=len(plan["tasks"]),complete=len(batches),success=done["ok"],gpu_seconds=seconds)
        jobs[tag]=[b["result"] for b in batches]
    rows=[d for q in queues.values() for d in q["devices"].values() if d["status"]=="success"]
    points=sorted([(r["start"],1) for r in rows]+[(r["end"],-1) for r in rows])
    peak=int(np.cumsum([p[1] for p in points]).max())
    ledger=dict(versions=snapshot,queues=queues,leases=len(rows),peak_concurrency=peak,
                sampled_peak_mib=max(v["used_peak"] for v in rows),samples=sum(v["samples"] for v in rows),
                seconds=sum(v["gpu_seconds"] for v in queues.values()),devices=sorted({r["device"] for r in rows}))
    return ledger,jobs


def inspect_account(ledger):
    leases={}
    samples=0
    times=0.
    for name,q in ledger["queues"].items():
        assert q["version"] in ledger["versions"]
        assert q["complete"]==q["planned"] if q["success"] else q["complete"]==0
        for idx,v in q["devices"].items():
            assert idx==str(v["device"])
            if v["status"]!="success": continue
            assert v["checks"]==3 and v["rc"]==0 and v["samples"]>0
            times+=v["end"]-v["start"]
            samples+=v["samples"]
            leases.setdefault(idx,[]).append((v["start"],v["end"]))
    for values in leases.values():
        ordered=sorted(values)
        assert all(b<=c for (_,b),(c,_) in zip(ordered,ordered[1:]))
    assert abs(ledger["seconds"]-times)<1.e-5 and ledger["samples"]==samples
    assert sum(len(v) for v in leases.values())==ledger["leases"]


def training(z,jobs):
    result={}
    checked=json.loads(z.read("verified.json"))
    for key,part,tag,tests,choose in (("primary","training","bench_train",["fit_set"],"calibration"),
                                    ("revision","revision","r24_speed",["r24_fit_a","r24_fit_b"],"r24_cal")):
        meta=a.bundle(key)
        raw=z.read("data/"+part+".json")
        assert digest(raw)==meta["training"]
        data={}
        for name,items in json.loads(raw)["items"].items():
            for item in items:
                assert checked["data/"+name+"/"+item["file"]]==[item.get("size",item.get("bytes")),item["sha"]]
            data[name]=dict(batches=len(items),specimens=sum(i["n"] for i in items),families=sum(i["families"] for i in items),
                            bytes=sum(i.get("bytes",i.get("size")) for i in items),rate_median=statistics.median(i["rate"] for i in items))
        weights=[v for t in tests for v in jobs[t]]
        assert {v["file"]:v["sha"] for v in weights}==meta["weights"]
        assert all(checked["private/"+k][1]==v for k,v in meta["weights"].items())
        result[key]=dict(batches=data,training=weights,policies={v.get("version",v.get("variant")):v["best"] for v in jobs[choose]},
                         benchmark=jobs[tag][0])
    return result


def inspect_training(result):
    for key,group in result.items():
        m=a.bundle(key)
        assert len(group["training"])==len(m["weights"])==16
        assert len(group["policies"])==2
        assert all(m["policy"][k]==v for k,v in group["policies"].items())
        assert {v["file"]:v["sha"] for v in group["training"]}==m["weights"]
        for row in group["training"]:
            curve=row["curve"]
            assert len(curve)==row["epochs"] and [v["epoch"] for v in curve]==list(range(1,row["epochs"]+1))
            assert row["best"]==min(v["validation"] for v in curve)==curve[row["selected"]-1]["validation"]
            assert row["bs"]==group["benchmark"]["choice"]["bs"] and row["graph"]==group["benchmark"]["choice"]["graph"]
            assert row["n"]==group["batches"]["fit" if key=="primary" else "expansion"]["specimens"]
            assert row["nv"]==group["batches"]["validation" if key=="primary" else "expval"]["specimens"]
            assert row["parameters"]==(271306 if key=="primary" else 235458)


def contract(jobs):
    results={}
    for stage in ("contract01","r24_contract"):
        tests,contacts={},{}
        for u in jobs[stage]:
            row={k:v for k,v in u.items() if k!="summary"}
            if "variations" in u: tests[u["mode"]]=row
            else: contacts[u["mode"]]=row
        results[stage]=dict(tests=tests,exposed=contacts)
    return results


def inspect_contract(q):
    for key,r in q.items():
        assert len(r["tests"])==10 and set(r["exposed"])=={"tie","trio"}
        for name,test in r["tests"].items():
            assert test["invalid"]==(3 if name=="one" else 4)
            assert max(test["maximum"].values())==0
            for variant,w in test["variations"].items():
                if variant in ("set","refined"): assert max(w.values())==0
                if variant=="padding": assert max(w.values())<=2.e-6
            if name in ("long","quad"): assert test["permutations"]==24
            if name=="trio": assert test["permutations"]==6
        for row in r["exposed"].values():
            old,new=[row["metrics"][k] for k in ("zero_index","physical")]
            assert old["cut_change"]>0 and old["delta_impulse"]>0
            assert new["struck"]==64 and new["cut_change"]==new["delta_impulse"]==0


def cpu(z,kind):
    rows=[]
    for seed in range(101,109):
        for method in ("refined","set"):
            lines=z.read(f"products/{kind}_{seed}_{method}.txt").decode().strip().splitlines()
            assert len(lines)==(6 if seed==101 else 2)
            for line in lines:
                ok,sample_seed,mode,n,classes,x,y,e=line.split()
                assert ok=="VERIFIED" and int(sample_seed)==seed
                rows.append(dict(method=method,seed=seed,mode=mode,slots=int(n),classes=int(classes),
                                 probability=float(x),position=float(y),restart=float(e)))
    assert len(rows)==40
    return rows


def derive_base(z):
    inventory=checked_zip(z)
    ledger,jobs=accounting(z)
    inspect_account(ledger)
    work=training(z,jobs)
    inspect_training(work)
    actions=contract(jobs)
    inspect_contract(actions)
    for key,tag in (("primary","main24b"),("revision","r24_score")):
        assert {r["name"]:r for r in jobs[tag]}=={v["name"]:v for v in a.get(a.EVIDENCE/f"{key}-sources.json")["rows"]}
        for stage,value in a.bundle(key)["programs"].items():
            assert ledger["queues"][stage]["version"]==value
    out=dict(ledger=ledger,training=work,contract=actions,acquisition=jobs["data_rate"][0],
             cpu={k:cpu(z,k) for k in ("cpu","aligned","release","stable") if f"products/{k}_101_set.txt" in inventory})
    return out,jobs


if __name__=="__main__":
    import sys
    with ZipFile(sys.argv[1]) as z:
        out,jobs=derive_base(z)
        q=out["ledger"]
        print("GPU",q["leases"],q["seconds"],q["samples"],q["sampled_peak_mib"],q["peak_concurrency"])
        for tag,run in q["queues"].items():
            print(tag,run["complete"],round(run["gpu_seconds"],2),round(run["elapsed"],2))
