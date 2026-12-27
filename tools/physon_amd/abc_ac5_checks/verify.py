"""Verify the extra fixed-scale diagnostic and strictly chronological executions from archived rows."""
from pathlib import Path
import hashlib,json,tarfile,gzip,csv,sys,io,argparse
import numpy as np
DIR=Path(__file__).resolve().parent
ROOT=DIR.parents[2]
SRC=DIR.parent/"abc_ac5"
sys.path.insert(0,str(SRC))
from analysis_shared import crossed,grid,load,digest
HERE=ROOT/"results/abc_ac5_checks"
MAIN=HERE.parent/"abc_ac5/records"
R=HERE/"records"


def raw(path):
    if path.is_file():return path.read_bytes()
    return gzip.decompress(path.with_suffix(".json.gz").read_bytes())


def summary(archive=None):
    # Two immutable source versions. Preserve the failed assertion on the original mesh.
    check=load(HERE/"supp05/records/lock.json")["settings"]
    assert check["parent"]==digest(MAIN/"lock.json")
    if archive:
        assert digest(archive)==(HERE/"archive.sha256").read_text(encoding="ascii").strip()
        contents={}
        with tarfile.open(archive) as tar:
            for item in tar:
                if item.isfile():contents[item.name]=hashlib.sha256(tar.extractfile(item).read()).hexdigest()
    by={"mesh":[],"novel":[]}
    tests={};leases=[];stopped=[]
    for name in ("supp05","supp06"):
        sub=HERE/name;stats=sub/"records"; lock=load(stats/"lock.json")
        assert lock["settings"]==check
        assert all(digest(stats/f"{k}-receipt.json")==digest(MAIN/f"{k}-receipt.json") for k in "ac")
        for src,h in lock["program"].items():
            f=Path(src).name
            if f=="downstream.py":
                p=DIR/("first.py" if name=="supp05" else "downstream.py")
            elif src.startswith("protocol/"):p=ROOT/"docs"/f
            elif f in ("launch.py","common.py"):p=DIR.parent/"v3_p2"/f
            else:p=SRC/f
            assert digest(p)==h,p
        if archive:
            for folder in ("records","state"):
                for p in (sub/folder).rglob("*"):
                    if p.is_file():
                        k=p.relative_to(HERE).as_posix()
                        if k.endswith(".json.gz"):
                            assert contents[k[:-3]]==hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest()
                        else:assert contents[k]==digest(p)
            with tarfile.open(archive) as tar:
                stream=tar.extractfile("source/"+name+".tgz")
                with tarfile.open(fileobj=io.BytesIO(stream.read()),mode="r:gz") as snap:
                    assert all(hashlib.sha256(snap.extractfile(k).read()).hexdigest()==h for k,h in lock["program"].items())
        for f in sorted(stats.glob("*/queue.json")):
            q=load(f)
            assert q["registered"]>lock["at"] and q["finished"]>q["registered"] and q["astra_calls"]==0
            for k,h in q["sources"].items():
                assert lock["program"][("protocol/" if k.endswith(".md") else "src/")+k]==h
            for worker,val in q["codes"].items():
                root=sub/"state"/worker
                held,release=load(root/"lock.json"),load(root/"release.json")
                assert held["gpu"]==release["gpu"] and val==release["code"]
                assert bool(val)==(q["phase"]=="j-probeqa")
                for before in ("before","after"):
                    row=held[before]
                    assert row["load"]<=10 and row["memory"]<512 and not row["reserved"] and not row["process"]
                leases.append(release["seconds"])
            for job in q["jobs"]:
                if job["status"]!="done":
                    assert name=="supp05" and job["name"]=="mesh_101" and job["error"]=="AssertionError"
                    stopped.append(job["name"]);continue
                outcome=json.loads(raw(f.parent/(job["name"]+".json")))["result"]
                arm=outcome["test"]
                assert arm in by and outcome["physics"]<2.e-5 and (arm=="mesh")==bool(name=="supp06")
                table=stats/"tables"/outcome["table"]
                assert digest(table)==outcome["sha"]
                with gzip.open(table,"rt",encoding="utf8") as stream:
                    rows=list(csv.DictReader(stream))
                assert len(rows)==outcome["rows"]==128
                if arm=="novel":
                    tests[job["name"]]=dict(physics=outcome["physics"],gap=max(c["delta"] for c in outcome["checks"]),
                          serial=sum(c["serial"] for c in outcome["checks"]))
                    assert tests[job["name"]]["gap"]<1.e-5
                by[arm].extend(rows)
    assert stopped==["mesh_101"]
    result={}
    for name,rows in by.items():
        assert len(rows)==1024 and len({(v["case"],v["seed"],v["variant"]) for v in rows})==1024
        data={k:grid(rows,k,64,2) for k in rows[0] if k not in ("case","seed","variant")}
        measures={k:float(v.mean()) for k,v in data.items()}
        effects={}
        if name=="novel":
            for a,b in (("point_x","prior_x"),("point_x","swap_x"),("allcost","point_cost"),("total","start")):
                effect=crossed(data[a]-data[b],seed=lock["settings"]["rng"])
                effect["relative"]=float(data[a].mean()/data[b].mean()-1.)
                effects[a+"_"+b]=effect
        result[name]=dict(means=measures,contrasts=effects)
    return dict(diagnostic=True,panels=result,serial=sum(t["serial"] for t in tests.values()),
                max_gap=max(t["gap"] for t in tests.values()),leases=len(leases),gpu_hours=sum(leases)/3600,
                reference=lock["settings"]["parent"],archive=(HERE/"archive.sha256").read_text().strip())


def rounded(x):
    if isinstance(x,dict):return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,float):return round(x,10)
    return x


if __name__=="__main__":
    assert __debug__
    args=argparse.ArgumentParser()
    args.add_argument("--archive",type=Path);args.add_argument("--save",action="store_true")
    opts=args.parse_args()
    s=summary(opts.archive)
    output=HERE/"summary.json"
    if opts.save:
        with output.open("x",encoding="utf8",newline="\n") as f:f.write(json.dumps(s,indent=2,sort_keys=True,allow_nan=False)+"\n")
    assert rounded(load(output))==rounded(s)
    h="".join(digest(f)+"  "+f.relative_to(HERE).as_posix()+"\n" for f in sorted(HERE.rglob("*")) if f.is_file() and f.name!="SHA256SUMS")
    if opts.save:
        with (HERE/"SHA256SUMS").open("x",encoding="utf8",newline="\n") as f:f.write(h)
    assert h==(HERE/"SHA256SUMS").read_text(encoding="utf8")
    print("CHRONOLOGY",s["serial"],"matched decisions",s["max_gap"],"max error, GPU h",s["gpu_hours"])
