"""Export only paired per-family error differences from the previously scored trajectories."""
import csv
import os
from pathlib import Path
import numpy as np
from gate32 import W,S,R,read,digest

DATA={
    "32":(Path(os.environ["P32"]),Path(os.environ["S32"]),"score","score","RDT"),
    "32y":(Path(os.environ["PY_STAGE"]),Path(os.environ["SY"]),"confirm-run","compare","RDT"),
    "33a":(Path(os.environ["PZ"]),Path(os.environ["SZ"]),"score","roll","RD"),
    "33b":(W,S,"score","finalB","D")
}
PHASES={"32":"p32","32y":"p32y","33a":"p33a","33b":"p33b"}


def extract(code,arm,seed):
    w,s,stage,prefix,_=DATA[code]
    names=[f"{prefix}{arm}_{seed}"] if code!="33b" else [f"finalB_{seed-42+i}" for i in (0,5,10)]
    blocks=[]
    for name in names:
        z=s/"stats"/(name+".npz")
        report=read(w/"records"/stage/(name+".json"))["result"]
        assert report["stats_sha"]==digest(z)
        with np.load(z,allow_pickle=False) as a:
            blocks.append({k:a[k] for k in a.files})
    return {k:np.concatenate([v[k] for v in blocks],0) for k in blocks[0]}


def main():
    rows=[]
    for stage,(_,_,_,_,arms) in DATA.items():
        n=512 if stage=="33b" else 256
        ix=4 if stage=="32" else 2
        for arm in arms:
            results=[extract(stage,arm,seed) for seed in range(42,47)]
            def effect(tag,key1,key2,late=False):
                root=("o32_" if late else "o19_") if stage=="32y" else ""
                flags="valid_76" if stage=="32" else root+"valid"
                ok=results[0][flags][:n,ix].astype(bool)
                assert all(np.array_equal(z[flags][:n,ix],ok) for z in results)
                d=np.stack([z[root+key1][:n]-z[root+key2][:n] for z in results])
                assert d.shape[0]==5 and np.isfinite(d).all()
                for i in range(n):
                    entry=dict(stage=stage,arm=arm,contrast=tag,family=i,valid16=int(ok[i]))
                    for name,t,j in (("p16",ix,0),("end",-1,0),("vel",-1,1)):
                        entry.update({name+str(s+42):v for s,v in enumerate(d[:,i,t,j])})
                    rows.append(entry)
            effect("commit","write" if stage in ("32","32y") else "A0","record")
            if stage=="32y":
                effect("policy","policy","write")
                if arm=="D":
                    effect("hybrid19","hybrid","write")
                    effect("hybrid32","hybrid","write",True)
            if stage=="33a" and arm=="D":
                effect("neighbor","A2","A1")
                effect("attention","A2","Mean")
                effect("coarse","A4","A3")
                effect("fixed","A3","A0")
            if stage=="33b":
                effect("quota","risk256","A0")
                effect("scheduler","gain256","risk256")
                effect("full_budget","risk3026","A0")
    folder=R/"sensitivity"
    folder.mkdir()
    for group in ("main","other"):
        data=[v for v in rows if (v["contrast"]=="commit")== (group=="main")]
        with (folder/f"{group}.csv").open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        print(group,len(data))


if __name__=="__main__":
    main()
