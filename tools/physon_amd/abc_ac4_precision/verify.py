"""Check supplemental numerical robustness, keeping the original decision immutable."""
import sys,tarfile,hashlib,json,io,argparse
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
SRC=P.parent/"abc_ac4"
sys.path.insert(0,str(SRC))
from analysis_shared import digest,details,records,crossed,grid,load

ROOT=P.parents[2]
HERE=ROOT/"results/abc_ac4_precision"
MAIN=ROOT/"results/abc_ac4"
R=HERE/"records"
SHA="e983af468a89c696f03039af2a74a8508b14a82007f876fa164a7220f60bbefa"


def compute(archive=None):
    cfg=load(R/"lock.json")
    check=cfg["settings"]
    assert check["main"]==digest(MAIN/"records/lock.json")
    assert all(digest(MAIN/"records/tables"/f)==h for f,h in check["inputs"].items())
    for name,value in cfg["program"].items():
        k=Path(name).name
        ref=P/k if k=="downstream.py" else (P.parent/"v3_p2"/k if k in ("launch.py","common.py")
                else ROOT/"docs"/k if name.startswith("protocol/") else SRC/k)
        assert digest(ref)==value,k
    if archive:
        assert digest(archive)==SHA
        with tarfile.open(archive,"r:gz") as t:
            for sub in ("records","state"):
                for f in (HERE/sub).rglob("*"):
                    if f.is_file():assert t.extractfile(f.relative_to(HERE).as_posix()).read()==f.read_bytes()
            with tarfile.open(fileobj=io.BytesIO(t.extractfile("source/supp04.tgz").read()),mode="r:gz") as scripts:
                for k,v in cfg["program"].items():assert hashlib.sha256(scripts.extractfile(k).read()).hexdigest()==v
    rows=list(records(R,"j-fine"));trials=list(details(R,"j-fine"))
    lock=load(HERE/"state/j-fine-w0/lock.json")
    release=load(HERE/"state/j-fine-w0/release.json")
    q=load(R/"j-fine/queue.json")
    assert all(not lock[t]["reserved"] and not lock[t]["process"] and lock[t]["load"]<=10 and lock[t]["memory"]<512 for t in ("before","after"))
    assert lock["gpu"]==release["gpu"] and release["code"]==0
    assert q["workers"]==1 and cfg["at"]<q["registered"] and q["astra_calls"]==0
    assert all(t["origin_gap"]<1e-5 for t in trials)
    assert len({(r["arm"],r["case"],r["seed"],r["split"]) for r in rows})==len(rows)==256*8*2*9
    result={}
    for panel in ("test","both"):
        result[panel]={}
        current=load(MAIN/"decision.json")["panels"][panel]["table"]
        for step in check["steps"]:
            table={a:grid([r for r in rows if r["split"]==panel and r["arm"]==a],"v"+str(step),256) for a in check["methods"]}
            values={a:float(q.mean()) for a,q in table.items()}
            if step==160:assert all(abs(current[a]["total"]-v)<2.e-7 for a,v in values.items())
            comps={}
            for arm in ("goal","none","paired","two","one","point","mean","pre"):
                d=table["roll"]-table[arm]
                out=crossed(d,seed=check["rng"]) if arm in ("goal","paired","none","one") else dict(delta=float(d.mean()))
                out["relative"]=float(d.mean()/table[arm].mean())
                comps[arm]=out
            result[panel][str(step)]=dict(table=values,contrasts=comps)
    return dict(panels=result,unique=sum(t["unique"] for t in trials),decisions=sum(t["decisions"] for t in trials),
                gpu_hours=release["seconds"]/3600,primary=check["main"],archive=SHA,
                source=cfg["program"],role="numerical_sensitivity_only")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions are required")
    arg=argparse.ArgumentParser()
    arg.add_argument("--archive",type=Path)
    arg.add_argument("--save",action="store_true")
    opts=arg.parse_args()
    val=compute(opts.archive)
    f=HERE/"sensitivity.json"
    def norm(v):
        if isinstance(v,dict):return {k:norm(x) for k,x in v.items()}
        return float(format(v,".10g")) if isinstance(v,float) else v
    if opts.save:
        with f.open("x",encoding="utf8",newline="\n") as stream:stream.write(json.dumps(val,sort_keys=True,indent=2,allow_nan=False)+"\n")
    assert norm(load(f))==norm(val)
    contents="".join(digest(k)+"  "+k.relative_to(HERE).as_posix()+"\n" for k in sorted(HERE.rglob("*")) if k.is_file() and k.name!="SHA256SUMS")
    index=HERE/"SHA256SUMS"
    if opts.save:
        with index.open("x",encoding="utf8",newline="\n") as stream:stream.write(contents)
    assert index.read_text()==contents
    print("REFINEMENT",val["unique"],"distinct physical paths",val["decisions"],"fixed decisions",val["gpu_hours"],"GPU h")
    for k,v in val["panels"].items():
        print(k,[(step,round(100*x["contrasts"]["goal"]["relative"],5)) for step,x in v.items()])
