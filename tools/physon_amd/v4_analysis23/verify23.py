"""One-command NumPy replay of the registered comparisons, data manifests and optional offline delivery."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import argparse,hashlib,sys,json,zipfile,subprocess,tarfile,io,tempfile,datetime as dt
from pathlib import Path
from panels import ROOT,RESULT,HERE,read,sha,lock,EXTRA
import statistics23,confirmations,coverage_stats,bridge_stats

EXPECTED={"base":"b5557a9a1fab6526526429ae9f450dd948bc74ecd1c9c9b864542a3928627db4",
          "recovery":"d203f4616141680f36274bb12b2f7d1d7975c9d7549b666831fe52005a8b48b5",
          "robust":"24b3a72ad7f52827ddfdf1d4966db3846daa027e667d2acf4cc4a590e08305fc",
          "coverage":"1fbb54896575e505919ea86d1082bbc078f244a23fd0b162ee0ec77bfd5a703f",
          "integration":"915ab3c123e1f84c0e119d15829a1ba13bca5d88ddd40f71d98b95ab0d35e735"}
FOLDERS=dict(base="v4_continuity",recovery="v4_recovery23",robust="v4_robust21",coverage="v4_coverage23",
             integration="v4_integration23")
STAGES=dict(base="stage.py",recovery="stage_r.py",robust="stage_s.py",coverage="stage_c.py",integration="stage_b.py")


def h(b):
    return hashlib.sha256(b).hexdigest()


def confirm_sources():
    docs={}
    for key,fingerprint in EXPECTED.items():
        path=RESULT/("lock.json" if key=="base" else key+"_lock.json")
        assert sha(path)==fingerprint,key
        doc=read(path)
        docs[key]=doc
        name=doc.get("source",doc.get("version",doc.get("code")))
        path=HERE.parent/FOLDERS[key]/STAGES[key]
        with tempfile.TemporaryDirectory() as folder:
            token=subprocess.check_output([sys.executable,"-B",str(path),folder],text=True).split()[0]
            assert token==name[:16],(key,token,name)
            with tarfile.open(Path(folder)/("src-"+token+".tgz"),"r:gz") as tar:
                label="sources.json" if key=="base" else "manifest.json"
                raw=tar.extractfile(label).read()
                assert h(raw)==name
                index=json.loads(raw)
                assert index==doc["sources" if key=="base" else "files"]
                assert sorted(tar.getnames())==sorted([label,*index])
                for f,digest in index.items():
                    assert h(tar.extractfile(f).read())==digest
    records=read(RESULT/"storage.json")
    expected={k:v for d in docs.values() for k,v in d.get("weights",{}).items()}
    assert len(expected)==56 and expected=={k:v["sha"] for k,v in records["weights"].items()}
    assert sum(v["bytes"] for v in records["manifests"].values())==records["cache_bytes"]==7637302720
    assert sum(v["files"] for v in records["manifests"].values())==records["cache_files"]==256
    print("PASS sources, five frozen manifests, 56 checkpoint digests and training-cache inventory",flush=True)


def confirm_shards():
    total=0
    counts={}
    for topic,expected in [*lock()["panels"].items(),*EXTRA.items(),*confirmations.EXPECTED.items(),
                           ("coverage",dict(base=128,cross=128)),("integration",dict(base=64,cross=64))]:
        z=read(RESULT/"proof"/(topic+".json"))
        if topic in EXTRA:
            assert z["mode"]=="verify" and z["sources"]==lock()["version"]
        else:
            assert z["lock"]==EXPECTED.get(topic,EXPECTED["base"])
        planned={(k,j) for k,n in expected.items() for j in range(0,n,32)}
        actual=[(r["panel"],r["start"]) for r in z["items"]]
        assert len(actual)==len(planned) and set(actual)==planned
        for r in z["items"]:
            assert len(r["sha"])==64 and int(r["sha"],16)>0
            if topic not in EXTRA:
                assert r["lock"]==z["lock"] and r["families"]==32 and r["seeds"]==list(range(101,109))
            if topic!="coverage":
                assert [q["seed"] for q in r["info"]]==list(range(101,109))
                assert all(q.get("max_residual",q.get("residual",1.))<=2.e-5 for q in r["info"])
            if topic=="world":
                assert all(q["exact_fields"]==12 for q in r["info"])
            if topic=="recovery":
                if r["panel"]=="notch":
                    assert all(q["first96_exact"] for q in r["info"])
                else:
                    assert all(q["exact"]==12 and q["topology_unchanged"] for q in r["info"])
        counts[topic]=sum(expected.values())
        total+=len(actual)
    order=read(RESULT/"proof/order.json")
    assert order["lock"]==sha(RESULT/"order_lock.json") and [r["start"] for r in order["rows"]]==[4096,4128]
    counts["order"]=64
    print("PASS",total+2,"score shards",counts,flush=True)


def account():
    d=read(RESULT/"ledger.json")
    jobs={q["job"]:q for q in d["jobs"]}
    leases=[q for q in jobs.values() if "device" in q]
    s=d["summary"]
    assert len(leases)==s["leases"]
    assert sum(q["elapsed"] for q in leases)==s["seconds"]
    assert sum(len(q["samples"]) for q in leases)==s["sample_count"]
    assert max(p[1] for q in leases for p in q["samples"])==s["max_mib"]
    assert all(a["end"]<=b["start"] for a,b in zip(leases,leases[1:]))
    for q in jobs.values():
        if "lease" in q:
            parent=jobs[q["lease"]]
            assert parent["start"]<=q["start"]<=q["end"]<=parent["end"]
    assert all(jobs[k]["rc"]==0 for k in s["formal"])
    assert sum(q["rc"]!=0 for q in jobs.values())==s["fault_jobs"]
    assert sum(r["rc"]!=0 for r in leases)==s["fault_leases"]
    assert sum(line.startswith("PASS") for k in ("check_runtime","check_seeds") for line in jobs[k]["checks"])==65
    assert sum(line.startswith("PASS") for line in jobs["check_integrated"]["checks"])==32
    assert sum(line.startswith("EXCHANGE_VERIFIED") for line in jobs["check_integrated"]["checks"])==8
    for name in ("test_world","test_events","test_breaks","test_geometry","test_ensemble","r_score","s_score","c_score","b_score"):
        q=jobs[name]
        source=EXPECTED["base"] if name.startswith("test_") else EXPECTED[{"r":"recovery","s":"robust","c":"coverage","b":"integration"}[name[0]]]
        if name not in ("test_geometry","test_ensemble"):
            assert source in q["args"]
        panel=read(RESULT/({"r":"recovery_lock.json","s":"robust_lock.json","c":"coverage_lock.json","b":"integration_lock.json"}[name[0]] if not name.startswith("test_") else "lock.json"))
        assert q["start"][:19]>=panel["created"][:19]
    assert jobs["order_check"]["rc"]==0 and sha(RESULT/"order_lock.json") in jobs["order_check"]["args"]
    print("PASS",len(leases),"serial GPU leases,",s["fault_jobs"],"nonzero returns, 97 portable runs, 8 label-exchange checks",flush=True)


def files(root):
    paths=(root/"SHA256SUMS").read_text(encoding="utf8").splitlines()
    seen=set()
    for line in paths:
        digest,suffix=line.split("  ",1)
        assert suffix not in seen
        seen.add(suffix)
        p=(root/suffix).resolve()
        assert p.is_relative_to(root.resolve()) and p.is_file() and sha(p)==digest,p
    print("PASS",len(seen),root.name,"hashes",flush=True)


def archive(folder,video=True):
    archive=folder/"physon-ft21-23-runtime.zip"
    assert sha(archive)=="c5d4ecfd26fa5f30b6cebad3d9a1b582077c971495a7ab638dbe900d89957bd8"
    with zipfile.ZipFile(archive) as z:
        parent="physon-continuity/"
        index=json.loads(z.read(parent+"inventory.json"))
        assert len(index)==818 and {parent+f for f in index}|{parent+"inventory.json"}==set(z.namelist())
        assert sum(k.endswith(".pt") for k in index)==296
        assert index["portable23.py"]==sha(HERE/"portable23.py")
        for f,value in index.items():
            assert h(z.read(parent+f))==value
    extended=folder/"physon-ft21-23-integrated.zip"
    assert sha(extended)=="a06a091eee188d0a2f4868df9ef6afbedfd9df2eaa3f1d7fa32d9c9b44f73707"
    with zipfile.ZipFile(extended) as z:
        updated=json.loads(z.read(parent+"inventory.json"))
        assert {parent+f for f in updated}|{parent+"inventory.json"}==set(z.namelist())
        assert set(updated)-set(index)=={"transfer23.py","inputs/material_order.npz"}
        assert all(updated[k]==v for k,v in index.items())
        assert updated["transfer23.py"]==sha(HERE/"transfer23.py")
        for name,value in updated.items():
            assert h(z.read(parent+name))==value
    with zipfile.ZipFile(folder/"versions.zip") as z:
        meta=json.loads(z.read("checks.json"))
        assert set(meta)|{"checks.json"}==set(z.namelist())
        for f,value in meta.items():
            assert h(z.read(f))==value
        for f in read(RESULT/"ledger.json")["bundles"]:
            assert f["sha"]==meta["bundles/"+f["file"]]
        for name,value in read(RESULT/"storage.json")["manifests"].items():
            assert meta["private/"+name]==value["sha"]
    qa=read(folder/"qa/checks.json")
    assert qa["full"] and qa["offline"] and not qa["failures"] and len(qa["views"])==35
    from check_render import inspect as inspect_positions
    assert inspect_positions(folder/"unload")==read(RESULT/"proof/render_check.json")
    for name,args in [("audit_rest.py",[folder/"unload",folder/"unload/source.npz"]),
                      ("topology_audit.py",[folder/"unload"]),("build_lab.py",[folder,folder/"FT21-23-lab.html"])]:
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/name),*[str(f) for f in args],"--check"],check=True,stdout=subprocess.DEVNULL)
    for name in ("FT21-23-physics","FT21-23-research"):
        movie=folder/(name+".mp4")
        record=read(movie.with_suffix(".json"))
        assert sha(movie)==record["sha"] and sum(len(s["frames"]) for s in record["scenes"])==record["frames"]
        if video:
            data=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_streams","-of","json",str(movie)]))["streams"]
            assert len(data)==1 and int(data[0]["nb_read_frames"])==record["frames"]
    print("PASS offline models, source history, original and corrected movies, glass trajectories and regenerated lab",flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path)
    p.add_argument("--no-video",action="store_true")
    a=p.parse_args()
    confirm_sources()
    confirm_shards()
    files(RESULT)
    account()
    for t in statistics23.STUDIES:
        statistics23.evaluate(t,True)
    for t in confirmations.EXPECTED:
        confirmations.evaluate(t,True)
    coverage_stats.evaluate(True)
    bridge_stats.evaluate(True)
    import order_stats
    order_stats.evaluate(True)
    if a.archive:
        archive(a.archive.resolve(),not a.no_video)
    print("PASS FT21-23 primary, disjoint confirmations, coverage, integration and original failures")


if __name__=="__main__":
    main()
