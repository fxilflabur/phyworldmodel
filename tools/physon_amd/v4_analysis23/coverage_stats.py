"""Matched coverage experiments and five-factor response diagnostics."""
import os
for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env]="1"
from pathlib import Path
import argparse,math
import numpy as np
from panels import RESULT,read,put,sha,write_csv,fetch
from statistics23 import Paired,improvement,f1,roundjson

ARMS=("original","narrow","broad")


def validate_coverage(panel,d,n):
    assert n==128 and panel in ("base","cross")
    for arm in ARMS:
        for k in ("truth","ref_outside"):
            assert np.array_equal(d[arm+"_"+k],d["original_"+k])
            assert (d[arm+"_"+k]==d[arm+"_"+k][:1]).all()
        assert np.array_equal(abs(d[arm+"_new"]-d[arm+"_truth"]),d[arm+"_count_error"])
        assert (d[arm+"_timed"]<=d[arm+"_pair_match"]).all()
        for k in ("modulus","critical","viscosity","damper","spring"):
            assert (d[arm+"_"+k][:,:,0]==d[arm+"_"+k][:,:,1]).all()
        assert (d[arm+"_outside"]<=d[arm+"_new"]).all()


def collect(src):
    h=read(RESULT/"coverage_lock.json")
    assert h["seeds"]==list(range(101,109)) and h["panels"]==dict(base=128,cross=128)
    index=read(src/"index.json")
    assert index["track"]=="coverage" and index["lock"]==sha(RESULT/"coverage_lock.json")
    assert len(index["items"])==8
    for panel,n in h["panels"].items():
        rows=[]
        for item in index["items"]:
            if item["panel"]!=panel:
                continue
            f=src/f"{panel}_{32*len(rows):04d}.npz"
            assert item["sha"]==sha(f) and item["seeds"]==h["seeds"] and item["start"]==32*len(rows)
            assert item==read(f.with_suffix(".json")) and item["lock"]==index["lock"] and item["families"]==32
            with np.load(f,allow_pickle=False) as z:
                assert item["columns"]==sorted(z.files)
                row={k:z[k].astype(float) for k in z.files}
                assert all(v.shape==(8,32,2) for v in row.values())
                rows.append(row)
        assert len(rows)==4
        d={k:np.concatenate([r[k] for r in rows],1) for k in sorted(rows[0])}
        validate_coverage(panel,d,n)
        write_csv("coverage",panel,d)
    put(RESULT/"proof/coverage.json",index)


def summary(panel):
    d=fetch("coverage",panel)
    ref=d["original_truth"][:,:,1]-d["original_truth"][:,:,0]
    for arm in ARMS:
        diff=d[arm+"_new"][:,:,1]-d[arm+"_new"][:,:,0]
        same=np.sign(diff)==np.sign(ref)
        for name,val in (("delta",diff),("delta_abs",np.abs(diff-ref)),("correct",same.astype(float))):
            d[arm+"_"+name]=np.repeat(val[:,:,None],2,2)
    m=Paired(d,"coverage."+panel)
    keys=[a+"_"+b for a in ARMS for b in ("position","critical","modulus","viscosity","count_error",
                                             "timed","new","truth","pair_match","delta_abs","correct")]
    def compare(x):
        out={}
        for a in ARMS:
            out[a+"_timed"]=f1(x[a+"_timed"],x[a+"_new"],x[a+"_truth"])
            out[a+"_matched"]=f1(x[a+"_pair_match"],x[a+"_new"],x[a+"_truth"])
        for a in ARMS[:2]:
            for k in ("position","critical","count_error","modulus","viscosity","delta_abs"):
                out[a+"_"+k]=improvement(x["broad_"+k],x[a+"_"+k])
                out[a+"_"+k+"_abs"]=x["broad_"+k]-x[a+"_"+k]
            out[a+"_timing_gain"]=out["broad_timed"]-out[a+"_timed"]
            out[a+"_sign_gain"]=x["broad_correct"]-x[a+"_correct"]
        return out
    m.calculate(keys,compare)
    record=m.record()
    record["reference_delta_mean"]=float(ref.mean())
    record["reference_counts"]=dict(positive=int((ref[0]>0).sum()),negative=int((ref[0]<0).sum()),ties=int((ref[0]==0).sum()))
    if panel=="cross":
        record["position_criteria"]=all(m.positive(a+"_position",.25) for a in ARMS[:2])
        record["threshold_criteria"]=all(m.positive(a+"_critical",.75) for a in ARMS[:2])
    return record


def mechanisms():
    q=read(RESULT/"proof/factor.json")
    names=q["factors"]
    a=np.asarray(q["new"],dtype=float)
    assert a.shape==(32,2,2) and len(names)==5 and q["exact_total_replay"]
    d=a[:,:,1]-a[:,:,0]
    e=np.asarray(q["exterior"])
    out={"name":names,"original":a[0].tolist(),"reference":a[-1].tolist(),"reference_outer":e[-1].tolist()}
    def shapley(v):
        terms=[]
        for j in range(5):
            mask=1<<j
            effect=np.zeros_like(v[0])
            for k in range(32):
                if k&mask:
                    continue
                effect+=(v[k|mask]-v[k])/(5*math.comb(4,bin(k).count("1")))
            terms.append(effect)
        assert np.allclose(np.sum(terms,0),v[-1]-v[0])
        return {name:x.tolist() for name,x in zip(names,terms)}
    out.update(difference=shapley(d),counts=shapley(a),direct={name:d[1<<i].tolist() for i,name in enumerate(names)})
    diagnostic=read(RESULT/"proof/coverage_sky.json")
    out["retrained"]={}
    for arm in ARMS[1:]:
        values=np.array([val[arm]["new"] for val in diagnostic.values()])
        out["retrained"][arm]=dict(mean=values.mean(0).tolist(),low=values.min(0).tolist(),high=values.max(0).tolist(),
             direction_correct=(np.sign(values[:,:,1]-values[:,:,0])==np.sign(d[-1])).sum(0).tolist(),
             critical_error=float(np.mean([v[arm]["error"][1] for v in diagnostic.values()])))
    return out


def evaluate(check):
    result={k:summary(k) for k in ("base","cross")}
    b,c=result["base"],result["cross"]
    result["gates"]=dict(position=c["position_criteria"] and b["paired"]["original_position_abs"]["value"]<=.005,
                        threshold=c["threshold_criteria"] and b["paired"]["original_critical_abs"]["value"]<=.0015)
    result["mechanisms"]=mechanisms()
    result=roundjson(result)
    dest=RESULT/"summaries/coverage.json"
    if check:
        from math import isclose
        def same(x,y):
            if isinstance(x,dict):
                assert set(x)==set(y)
                for k,v in x.items():
                    same(v,y[k])
            elif isinstance(x,list):
                for a,b in zip(x,y,strict=True):
                    same(a,b)
            elif isinstance(x,float):
                assert isclose(x,y,abs_tol=4.e-10,rel_tol=1.e-8)
            else:
                assert x==y
        same(result,read(dest))
    else:
        put(dest,result)
    for key in ("base","cross"):
        x=result[key]
        print(key,{n:v for n,v in x["mean"].items() if n.endswith(("_correct","_position","_critical","_delta_abs"))})
    print(result["gates"],result["mechanisms"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.source:
        collect(a.source)
    evaluate(a.check)
