"""Export the independent revision outcomes without modifying the original experiment."""
import json
from statistics import median
import numpy as np
from gate32 import W,R,S,digest,read,success
from gatewave import assignment
from overview import write,OUT,cases,sensor_rows
from metrics7 import COLS
from confidence8 import COLUMNS
from quality9 import IMAGING
from cases8r import PATHS,MEDIA,TEST,sealed
from statistics8r import CONFIDENCE,CAMERA,GROUPS,metrics,paired,verdict

NAMES={"FT8":COLUMNS,"FT9":COLS}


def main():
    assert __debug__ and PATHS==CONFIDENCE and MEDIA==CAMERA
    lock=sealed()
    assert lock["at"]<read(R/"panel.json")["at"]<success("score",16)["registered"]
    raw={s:{k:np.full((448,8,len(NAMES[s])),np.nan) for k in opts} for s,opts in (("FT8",PATHS),("FT9",MEDIA))}
    pixels={k:np.full((448,8,4,len(IMAGING)),np.nan) for k in MEDIA}
    modes=np.full(448,-1)
    hit=np.zeros((448,8),bool)
    controls={}
    timing=[]
    prep=[]
    total=steps=0
    for j in range(16):
        seed,blocks=assignment(j)
        q=read(R/f"score/mainR_{j}.json")["result"]
        path=S/f"stats/mainR_{j}.npz"
        assert digest(path)==q["hash"] and q["panel"]==digest(R/"panel.json")
        assert q["seed"]==seed and list(blocks)==q["blocks"]
        total+=q["work_units"]
        steps+=q["scored_steps"]
        with np.load(path,allow_pickle=False) as z:
            data={k:z[k] for k in z.files}
        for i,b in enumerate(blocks):
            dest=slice(64*b,64*b+64)
            src=slice(64*i,64*i+64)
            r=q["logs"][i]
            assert TEST[b]==(r["group"],r["offset"]) and b==r["batch"]
            assert set(r["order"])==set(PATHS+MEDIA)
            if b not in controls:
                controls[b]=(r["digest"],r["bytes"])
                modes[dest]=data["layout"][src]
            assert controls[b]==(r["digest"],r["bytes"])
            assert np.array_equal(modes[dest],data["layout"][src])
            assert not hit[dest,seed-101].any()
            hit[dest,seed-101]=True
            prep.append(dict(batch=b,seed=seed,group=r["group"],sensor=r["capture_s"],read=r["read_s"],
                             codec=r["codec_s"],size=r["bytes"],sha=r["digest"]))
            for k in PATHS+MEDIA:
                cam=k in MEDIA
                v=r["paths"][k]
                assert v["n"]==64 and not any(v["violations"]) and v["finite"]
                assert max(v["residual"])<=32*np.finfo(np.float32).eps
                stage="FT9" if cam else "FT8"
                raw[stage][k][dest,seed-101]=data[k][src]
                if cam:
                    pixels[k][dest,seed-101]=data[k+"_pix"][src]
                timing.append(dict(stage=stage,path=k,batch=b,order=r["order"].index(k),group=r["group"],
                   seed=seed,seconds=v["seconds"],peak=v["peak"],gpu_ms=v["gpu_ms"],post_s=v["post_s"],residual=max(v["residual"])))
    assert hit.all() and total==64*len(timing)==448*8*(len(PATHS)+len(MEDIA)) and steps==128*total
    for g,(a,b) in GROUPS.items():
        assert np.bincount(modes[a:b]).tolist()==[(b-a)//4]*4
    for v in (*raw["FT8"].values(),*raw["FT9"].values(),*pixels.values()):
        assert np.isfinite(v).all()
    OUT.mkdir()
    camera=[]
    costs=[]
    rows,singles=metrics(raw,NAMES)
    for stage,items in raw.items():
        for name,values in items.items():
            write(stage+"_"+name+"_primary",cases(0,256,values,NAMES[stage],modes))
            write(stage+"_"+name+"_controls",cases(256,448,values,NAMES[stage],modes))
            t=[v for v in timing if v["path"]==name and v["group"]=="main"]
            secs=[v["seconds"] for v in t]
            assert len(secs)==32
            costs.append(dict(path=name,stage=stage,median=median(secs),p95=float(np.quantile(secs,.95)),n=2048,
                              rate=2048/sum(secs),peak=max(v["peak"] for v in t)))
        write("metrics_"+stage,[v for v in rows if v["stage"]==stage])
        write("seeds_"+stage,[v for v in singles if v["stage"]==stage])
    for k,x in pixels.items():
        write("pixels_"+k,sensor_rows(x))
        for g,(a,b) in GROUPS.items():
            z=x[a:b]
            accepted,avail,good,false,loc,sq,pre=z.sum((0,1,2))
            count=(b-a)*8*4
            camera.append(dict(group=g,path=k,coverage=accepted/(count*1600),recall=good/avail,precision=good/accepted,
                              local_mae=loc/good,rmse=np.sqrt(sq/good),before=pre/good,false=false/count))
    comparisons=paired(raw,NAMES,"main")+paired(raw,NAMES,"stress")
    gates=verdict(rows,comparisons)
    for k,x in (("vision",camera),("timing",timing),("performance",costs),("codec",prep),("paired",comparisons),("gates",gates)):
        write(k,x)
    final=dict(trajectories=total,substeps=steps,unique=448,lock=digest(R/"lock.json"),panel=digest(R/"panel.json"),
               energy=all(v["passed"] for v in gates[:2]),repair=all(v["correction"] for v in gates[:2]),
               compressed=all(v["passed"] for v in gates[2:]),violations=0,astra_calls=0,program=digest(W/"src/report8r.py"))
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(final,f,indent=2,allow_nan=False)
        f.write("\n")
    print(final,flush=True)
    for row in gates:
        print(row,flush=True)


if __name__=="__main__":
    main()
