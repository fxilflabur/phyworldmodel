"""Inventory this experiment only. Export aggregate device observations without UUIDs or credentials."""
import json,sys,hashlib,os,datetime,csv,io,zipfile,time,tarfile
from pathlib import Path
from statistics import mean,median

FAILED={
 "pilot22":"The short-history ablation left an absent value in the packer.",
 "pilot22b":"The equal-output assertion rejected a changed floating-point path at a different batch size.",
 "pilot22c":"Empty controls had no jump rows, but a packed null intervention had two zero rows.",
 "bench_events":"Host time indices were not legal during CUDA Graph capture. Replaced by the same on-device cadence.",
 "r_smoke":"The training-domain guard refused a cut requested in a pilot namespace. The interface test was moved to the example namespace.",
 "s_smoke":"A staging-path typo referred to the earlier package and no sensor script was started.",
 "b_visual":"The standalone renderer imported the material operator before parent initialization. Recovered through the separate bootstrap.",
 "integration23":"Aggregate status for b_visual. The independent pilot and formal transfer scorer continued and completed successfully."
}
FORMAL=("test_events","test_world","test_breaks","test_geometry","test_ensemble","r_score","s_score","c_score","b_score","order_check")


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for v in iter(lambda:fp.read(2097152),b""):
            h.update(v)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path,obj):
    with path.open("x",encoding="utf8") as fp:
        json.dump(obj,fp,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)
        fp.write("\n")


def storage(base,out):
    # Only original files from case-specific manifests. Exclude these files from Git.
    root=base/"private"
    items={}
    for f in sorted(root.glob("**/manifest.json")):
        meta=read(f)
        if "items" not in meta:
            continue
        k=f.relative_to(root).as_posix()
        count=0
        total=0
        for v in meta["items"]:
            path=f.parent/v["name"]
            if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or sha(path)!=v["sha"]:
                raise ValueError("Bad cache inventory")
            count+=1
            total+=path.stat().st_size
        items[k]=dict(files=count,bytes=total,sha=sha(f))
    weights={}
    for group in ("test","recovery","robust","coverage"):
        source=root/group/"lock.json"
        index=read(source)
        for name,h in index["weights"].items():
            path=root/("weights" if group=="test" else group)/name
            assert sha(path)==h and name not in weights
            weights[name]=dict(sha=h,bytes=path.stat().st_size)
    assert len(weights)==56
    write(out,dict(manifests=items,weights=weights,cache_files=sum(q["files"] for q in items.values()),
                   cache_bytes=sum(q["bytes"] for q in items.values()),weight_bytes=sum(q["bytes"] for q in weights.values())))
    print("VERIFIED",len(items),len(weights),sum(q["bytes"] for q in items.values()))


def iso(s):
    return datetime.datetime.fromisoformat(s.replace("Z","+00:00"))


def collect(base,out):
    rec=base/"records"
    ledger=[]
    for dr in sorted(k for k in rec.iterdir() if k.is_dir()):
        t=lambda name:(dr/name).read_text().strip()
        if not (dr/"rc").is_file():
            raise RuntimeError("Incomplete job "+dr.name)
        elapsed=(iso(t("end"))-iso(t("start"))).total_seconds()
        rc=int(t("rc"))
        if rc and dr.name not in FAILED:
            raise RuntimeError("Unexpected failure "+dr.name)
        row=dict(job=dr.name,start=t("start"),end=t("end"),elapsed=elapsed,rc=rc)
        if rc:
            row["reason"]=FAILED[dr.name]
        if (dr/"source").exists():
            row["source"]=Path(t("source")).name
        if (dr/"args").exists():
            row["args"]=t("args").splitlines()
        if (dr/"timing.jsonl").exists():
            row["timing"]=[json.loads(v) for v in t("timing.jsonl").splitlines()]
        if (dr/"parent").exists():
            row["lease"]=t("parent")
        if (dr/"gpu").exists():
            row["device"]=int(t("gpu"))
            observed=list(csv.reader((dr/"samples.csv").read_text().splitlines()))[1:]
            assert all(len(z)==6 and int(z[1])==row["device"] for z in observed)
            # Persist only relative sample time, allocation, activity and draw.
            observations=[]
            for j,z in enumerate(observed):
                when=datetime.datetime.strptime(z[0].strip(),"%Y/%m/%d %H:%M:%S.%f")
                if j==0: start=when
                observations.append([round((when-start).total_seconds(),3),int(z[3]),int(z[4]),float(z[5])])
            assert all(a[0]<b[0] for a,b in zip(observations,observations[1:]))
            if not observations:
                raise AssertionError(dr.name)
            row["samples"]=observations
            row["peak"]=max(q[1] for q in observations)
            row["util_avg"]=mean(q[2] for q in observations)
            row["device_window"]=observations[-1][0]
        if dr.name in ("check_runtime","check_seeds","check_integrated"):
            row["checks"]=[x for x in t("run.log").splitlines() if x.startswith(("PASS ","SEED ","resume-coordinate-max ","EXCHANGE_VERIFIED "))]
        ledger.append(row)
    ledger.sort(key=lambda r:(r["start"],r["job"]))
    pool=[q for q in ledger if "device" in q]
    assert all(iso(a["end"])<=iso(b["start"]) for a,b in zip(pool,pool[1:]))
    idx={q["job"]:q for q in ledger}
    for r in ledger:
        if "lease" in r:
            owner=idx[r["lease"]]
            assert "device" in owner and owner["start"]<=r["start"]<=r["end"]<=owner["end"]
    for name in (*FORMAL,"b_eager","b_eager_full","b_recovered","check_integrated"):
        assert idx[name]["rc"]==0
    assert {q["job"] for q in ledger if q["rc"]}==set(FAILED)
    print("RUNS",len(ledger),len(pool),len(FAILED))
    summary=dict(leases=len(pool),seconds=sum(r["elapsed"] for r in pool),
        active_window_seconds=round(sum(r["device_window"] for r in pool),3),
        fault_jobs=sum(bool(r["rc"]) for r in ledger),fault_leases=sum(bool(r["rc"]) for r in pool),
        max_mib=max(r["peak"] for r in pool),sample_count=sum(len(r["samples"]) for r in pool),
        training_alloc_mib=max(m.get("peak_mib",0.) for r in ledger for m in r.get("timing",[])),
        overlap=False,formal=list(FORMAL),gpu_ids=sorted(set(r["device"] for r in pool)))
    print(summary)
    zip_entries=[]
    for f in sorted((base/"bundles").glob("src-*.tgz")):
        with tarfile.open(f,"r:gz") as tf:
            values={n:hashlib.sha256(tf.extractfile(n).read()).hexdigest() for n in tf.getnames()}
            name="manifest.json" if "manifest.json" in values else "sources.json"
            meta=json.loads(tf.extractfile(name).read())
            assert all(values[n]==h for n,h in meta.items())
            assert values[name][:16]==f.stem.removeprefix("src-")
        zip_entries.append(dict(file=f.name,sha=sha(f),source=values[name],count=len(values)))
    write(out,dict(summary=summary,jobs=ledger,bundles=zip_entries))


def history(base,out):
    # Rollback evidence contains only staged source archives and experiment-owned program receipts.
    # The executable inference ZIP and heavy trajectories are distributed separately.
    eligible=[]
    for p in (base/"bundles").glob("src-*.tgz"):
        eligible.append(p)
    for d in (base/"records").iterdir():
        if not d.is_dir():
            continue
        for name in ("start","end","rc","source","args","parent","timing.jsonl"):
            f=d/name
            if f.is_file():
                eligible.append(f)
        for f in d.glob("*.json"):
            eligible.append(f)
        if (d/"rc").is_file() and (d/"rc").read_text().strip()!="0":
            f=d.with_suffix(".out")
            if f.exists():
                eligible.append(f)
    for f in (base/"private").glob("**/manifest.json"):
        eligible.append(f)
    hashes={}
    with zipfile.ZipFile(out,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(eligible)):
            k=p.relative_to(base).as_posix()
            assert p.is_file() and not p.is_symlink()
            assert not any(s in k.lower() for s in ("auth","password","credential","dpapi","private_key"))
            z.write(p,k)
            hashes[k]=sha(p)
        z.writestr("checks.json",json.dumps(hashes,indent=2,sort_keys=True))
    print("HISTORY",len(hashes),sha(out))


if __name__=="__main__":
    base=Path(os.environ["FT_ROOT"])
    mode=sys.argv[1]
    if mode=="storage":
        storage(base,base/"temp/storage.json")
    elif mode=="final":
        product=base/"temp/complete"
        product.mkdir()
        collect(base,product/"ledger.json")
        history(base,product/"versions.zip")
    else:
        raise SystemExit("Choose storage or final")
