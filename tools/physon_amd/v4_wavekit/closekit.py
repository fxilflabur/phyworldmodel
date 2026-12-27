"""Bounded, checked synthetic illustrations and independent cloud input/score inventory."""
from pathlib import Path
import zipfile
import numpy as np
from package_wave import R,W,S,WX,SW,LOCK,read,save,digest


def export():
    source=read(R/"package.json")
    files={}
    values={}
    for i in (8,9,10):
        r=read(R/f"qa/check{i}_101.json")["result"]
        assert r["status"]=="PASS" and r["release"]==source["sha"]
        for k,h in r["illustrations"].items():
            name=f"ft{i}/{k}.npz"
            f=W/"demo"/name
            assert digest(f)==h
            with np.load(f,allow_pickle=False) as z:
                assert np.isfinite(z["x"]).all() and not z["violations"].any()
                kind="solid" if i==10 else "paper"
                with np.load(W/(kind+"_ref.npz"),allow_pickle=False) as v:
                    assert np.array_equal(z["x"][:,0],v["x"][:,0])
                    dist=np.linalg.norm(z["x"]-v["x"],axis=-1).mean(2)
                values[name]=dict(end=float(dist[0,-1]),all_steps=int(dist.shape[1]),error=dist[0].tolist(),
                                  primary=int((z["first"]<=160).sum()) if i==10 else int((z["cause"]>0).sum()))
            files[name]=h
    for k,h in source["meta"]["demo"]["reference"].items():
        name=k+"_ref.npz"
        f=W/name
        assert digest(f)==h
        files[name]=h
    dest=S/"physon-wave-examples.zip"
    assert len(files)==17
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_STORED) as out:
        for k in files:
            f=W/k if "_ref." in k else W/"demo"/k
            out.write(f,"examples/"+k)
    with zipfile.ZipFile(dest) as f:
        assert not f.testzip()
    meta=dict(files=files,metrics=values,program=digest(Path(__file__)),name=dest.name,sha=digest(dest),size=dest.stat().st_size)
    save(R/"examples.json",meta)
    print("ILLUSTRATIONS",dest.name,dest.stat().st_size,meta["sha"],flush=True)


def audit():
    lock=read(WX/"records/lock.json")
    assert digest(WX/"records/lock.json")==LOCK
    panel=read(WX/"records/panel.json")
    heads=read(WX/"records/prepared.json")
    files={}
    for k,h in lock["weights"].items():
        files["models/"+k]=h
    for root,values in (("data",panel["files"]),("work",heads["files"]),("data",panel["volumes"])):
        for k,v in values.items():
            files[root+"/"+k]=v["sha"] if isinstance(v,dict) else v
    q=read(WX/"records/score/queue.json")
    assert all(x["status"]=="done" for x in q["jobs"]) and not any(q["codes"].values())
    for j in q["jobs"]:
        receipt=read(WX/"records/score"/(j["name"]+".json"))["result"]
        f=j["name"].replace("score10_","solid_")
        files["stats/"+f+".npz"]=receipt["hash"]
    for f in read(WX/"records/pilot-r1/probe10_101.json")["result"]["cache"]:
        files["work/"+f["name"]]=f["sha"]
    total=0
    for name,h in files.items():
        f=SW/name
        assert f.is_file() and digest(f)==h
        total+=f.stat().st_size
    save(R/"inventory.json",dict(hashes=files,bytes=total,program=digest(Path(__file__)),lock=LOCK))
    print("CLOUD",len(files),total,flush=True)


if __name__=="__main__":
    import sys
    {"export":export,"audit":audit}[sys.argv[1]]()
