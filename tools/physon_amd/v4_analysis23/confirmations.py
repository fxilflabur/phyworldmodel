"""Independent panels. Original acceptance results remain unchanged."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import argparse
from pathlib import Path
import numpy as np
from panels import read,sha,RESULT,put,VARIANTS,LOCK,write_csv
from statistics23 import Paired,improvement,f1,roundjson

EXPECTED={"robust":dict(base=64,noise=128,glitch=128,random=64,occluded=64,ood=64),
          "recovery":dict(base=128,long=128,joint=64,blank=32,notch=128)}


def validate(track,panel,d,n):
    assert n==EXPECTED[track][panel]
    assert all(q.shape==(8,n,2) and np.isfinite(q).all() for q in d.values())
    if track=="robust":
        for a in ("new","old"):
            for k in ("any","second","both","repeat"):
                for suffix in VARIANTS:
                    arr=d[f"{a}_{k}_{suffix}"]
                    assert np.isin(arr,[0,1]).all()
            assert (d[a+"_both_both"]<=d[a+"_second_both"]).all()
        for k in VARIANTS:
            assert (d["correct_"+k]<=d["altered_"+k]).all()
            assert np.array_equal(d["correct_"+k]+d["spurious_"+k],d["flagged_"+k])
            if panel in ("base","noise","occluded","ood"):
                assert not d["altered_"+k].any()
    elif panel=="notch":
        for a in ("observed","timed","base"):
            assert np.array_equal(d[a+"_truth"],d["base_truth"])
            assert (d[a+"_tp"]<=d[a+"_same"]).all()
    else:
        for a in ("base","learned","healed","swapped","direct"):
            assert np.array_equal(d[a+"_new"],d["base_new"])
        assert not d["healed_earlier"].any()
        for a in ("learned","swapped","direct"):
            assert np.array_equal(d[a+"_earlier"],d["base_earlier"])
            if panel=="blank":
                assert not d["visible"].any()
                for k in ("position","velocity","tp","pred"):
                    assert np.array_equal(d[a+"_"+k],d["base_"+k])


def collect(src,track):
    lock_path=RESULT/(track+"_lock.json")
    fingerprint=sha(lock_path)
    h=read(lock_path)
    assert h["trial"]==LOCK and h["seeds"]==list(range(101,109)) and h["panels"]==EXPECTED[track]
    index=read(src/"index.json")
    assert index["lock"]==fingerprint and index["track"]==track
    assert index["split"]==("verify" if track=="robust" else "independent")
    seen=set()
    for panel,n in h["panels"].items():
        rows=[]
        for i,item in enumerate(index["items"]):
            if item["panel"]!=panel:
                continue
            assert item["start"]==32*len(rows) and item["families"]==32 and item["seeds"]==h["seeds"]
            assert [v["seed"] for v in item["info"]]==h["seeds"]
            assert all(v["max_residual"]<=2.e-5 for v in item["info"])
            if track=="recovery":
                if panel=="notch":
                    assert all(v["first96_exact"] for v in item["info"])
                else:
                    assert all(v["exact"]==12 and v["topology_unchanged"] for v in item["info"])
            f=src/(item["name"]+".npz")
            assert sha(f)==item["sha"] and item==read(f.with_suffix(".json")) and item["lock"]==fingerprint
            e={}
            with np.load(f,allow_pickle=False) as z:
                assert sorted(z.files)==item["columns"]
                for k in z.files:
                    v=z[k].astype(float)
                    if track=="robust":
                        assert v.shape==(8,64,4)
                        for col,key in enumerate(VARIANTS):
                            e[k+"_"+key]=v[:,:,col]
                    else:
                        assert v.shape==(8,64)
                        e[k]=v
            rows.append(e)
            seen.add(i)
        assert len(rows)*32==n
        d={k:np.concatenate([r[k] for r in rows],1).reshape(8,n,2) for k in sorted(rows[0])}
        validate(track,panel,d,n)
        write_csv(track,panel,d)
        print("IMPORTED",track,panel,n,len(d),flush=True)
    assert len(seen)==len(index["items"])
    put(RESULT/"proof"/(track+".json"),index)


def recover(panel,d):
    m=Paired(d,"recover."+panel)
    if panel!="notch":
        keys=[arm+"_"+k for arm in ("base","direct","learned","healed","swapped")
              for k in ("position","velocity","last","tp","pred","new","timed")]
        def compare(z):
            out={}
            for arm in ("base","direct","healed","swapped"):
                for metric in ("position","velocity","last"):
                    out[arm+"_"+metric]=improvement(z["learned_"+metric],z[arm+"_"+metric])
                for metric in ("tp","timed"):
                    out[arm+"_"+metric]=f1(z["learned_"+metric],z["learned_pred"],z["learned_new"])-f1(z[arm+"_"+metric],z[arm+"_pred"],z[arm+"_new"])
            out["direct_over_base"]=improvement(z["direct_position"],z["base_position"])
            return out
        m.calculate(keys,compare)
        out=m.record()
        if panel in ("base","long"):
            out["observation_gate"]=bool(m.positive("base_position",.10) and m.positive("direct_position",.05) and
                                          m.raw["swapped_position"]>m.raw["learned_position"])
            out["memory_gate"]=m.positive("healed_position",.10)
        out["families_better"]={arm:int((m.avg["learned_position"].mean(0)<m.avg[arm+"_position"].mean(0)).sum()) for arm in ("base","direct","healed","swapped")}
        return out
    keys=[a+"_"+k for a in ("base","observed","timed") for k in
          ("tp","pred","truth","same","position","support","initial","dynamic","earlier","leakage","time_error","hard")]
    def compare(z):
        q={}
        for a in ("base","observed","timed"):
            q[a+"_f1"]=f1(z[a+"_tp"],z[a+"_pred"],z[a+"_truth"])
            q[a+"_all"]=f1(z[a+"_same"],z[a+"_pred"],z[a+"_truth"])
        for k,a,b in (("timing","timed","observed"),("sensing","observed","base"),("combined","timed","base")):
            q[k+"_f1"]=q[a+"_f1"]-q[b+"_f1"]
            q[k+"_untimed"]=q[a+"_all"]-q[b+"_all"]
            for metric in ("position","support","initial","earlier","dynamic","leakage","hard"):
                q[k+"_"+metric]=improvement(z[a+"_"+metric],z[b+"_"+metric])
        return q
    m.calculate(keys,compare)
    out=m.record()
    out["timing_gate"]=(m.positive("timing_f1",.01) and m.raw["timed_position"]<=1.03*m.raw["observed_position"] and
                        m.raw["timed_support"]<=1.05*m.raw["observed_support"])
    a=d["timed_support"].mean(0)
    b=d["observed_support"].mean(0)
    out["tail"]=dict(over=int((a>1.05*b).sum()),total=int(a.size),p95_delta=float(np.quantile(a-b,.95)))
    return out


def robust(panel,d):
    m=Paired(d,"robust."+panel)
    keys=[a+"_"+k for a in ("old","new") for k in
          ("any_none","second_both","both_both","repeat_first","repeat_late","position_both","position_none","velocity_both")]
    def compare(z):
        return dict(quiet=z["old_any_none"]-z["new_any_none"],second=z["new_second_both"]-z["old_second_both"],
                    both=z["new_both_both"]-z["old_both_both"],repeat=z["old_repeat_first"]-z["new_repeat_first"],
                    motion=improvement(z["new_position_both"],z["old_position_both"]),
                    quiet_motion=improvement(z["new_position_none"],z["old_position_none"]),
                    speed=improvement(z["new_velocity_both"],z["old_velocity_both"]))
    m.calculate(keys,compare)
    out=m.record()
    if panel=="glitch":
        out["gate"]=m.positive("quiet",.50) and m.raw["new_any_none"]<=.05 and m.rows["both"]["value"]>=-.05
    if panel=="noise":
        out["noise_criteria"]=m.positive("second",.10) and m.raw["new_any_none"]<=.05 and m.raw["new_repeat_first"]<=.10
    out["views"]={k:float(np.mean([d[k+"_"+s].mean() for s in VARIANTS])) for k in ("altered","flagged","correct","spurious")}
    return out


def evaluate(track,check=False):
    from panels import fetch
    out={}
    for p in EXPECTED[track]:
        d=fetch(track,p)
        v=(recover if track=="recovery" else robust)(p,d)
        out[p]=v
    if track=="robust":
        out["noise"]["gate"]=out["noise"]["noise_criteria"] and out["base"]["paired"]["second"]["value"]>=-.05
    out=roundjson(out)
    for p,q in out.items():
        print(p,{k:v for k,v in q.items() if k.endswith("gate")},{k:v["value"] for k,v in q["paired"].items()
               if k in ("base_position","direct_position","healed_position","sensing_f1","timing_f1","quiet","second","both")},flush=True)
    dest=RESULT/"summaries"/(track+".json")
    if check:
        def verify(x,y):
            if isinstance(x,dict):
                assert set(x)==set(y)
                for k in x: verify(x[k],y[k])
            elif isinstance(x,(list,float)):
                assert np.allclose(x,y,rtol=1.e-8,atol=3.e-10)
            else:
                assert x==y
        verify(out,read(dest))
    else:
        put(dest,out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("track",choices=list(EXPECTED))
    p.add_argument("--source",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.source:
        collect(a.source,a.track)
    evaluate(a.track,a.check)
