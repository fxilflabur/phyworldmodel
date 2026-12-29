"""Separate the contribution of motion, latent inversion, descriptor coding and material coverage."""
import argparse
from pathlib import Path
import numpy as np
from panels import RESULT,read,put,sha,write_csv,fetch
from statistics23 import Paired,improvement,roundjson,f1
ARMS=("original","forward","both","canonical","known_original","known_broad")


def validate_bridge(panel,d,n):
    assert n==64 and panel in ("base","cross")
    for arm in ARMS:
        assert np.array_equal(d[arm+"_new"],d["original_new"])
        assert np.array_equal(d[arm+"_actual"],d["original_actual"])
        assert (d[arm+"_timed"]<=d[arm+"_tp"]).all()
    for key in ("material","brier"):
        assert np.array_equal(d["original_"+key],d["forward_"+key])
    if panel=="base":
        for k in d:
            if k.startswith("both_"):
                assert np.array_equal(d[k],d[k.replace("both_","canonical_",1)])


def collect(src):
    info=read(RESULT/"integration_lock.json")
    assert info["space"]==2026122927 and info["panels"]==dict(base=64,cross=64) and info["seeds"]==list(range(101,109))
    doc=read(src/"index.json")
    assert doc["lock"]==sha(RESULT/"integration_lock.json") and len(doc["items"])==4
    for panel in info["panels"]:
        rows=[]
        for item in doc["items"]:
            if item["panel"]!=panel:
                continue
            assert item["start"]==32*len(rows) and item["families"]==32 and item["lock"]==doc["lock"]
            assert item["seeds"]==info["seeds"] and [r["seed"] for r in item["info"]]==info["seeds"]
            assert all(max(v["probe_residual"],v["max_residual"])<=2.e-5 for v in item["info"])
            assert all(v["prior_relabel"]==(panel=="cross") for v in item["info"])
            f=src/(item["name"]+".npz")
            assert sha(f)==item["sha"]
            with np.load(f,allow_pickle=False) as z:
                q={k:z[k].astype(float) for k in z.files}
                assert all(v.shape==(8,64) for v in q.values())
                rows.append(q)
        d={k:np.concatenate([r[k] for r in rows],1).reshape(8,64,2) for k in rows[0]}
        validate_bridge(panel,d,64)
        write_csv("integration",panel,d)
    put(RESULT/"proof/integration.json",doc)


def evaluate(check):
    out={}
    for panel in ("base","cross"):
        d=fetch("integration",panel)
        m=Paired(d,"integration."+panel)
        keys=[a+"_"+k for a in ARMS for k in ("position","velocity","last","timed","new","pred")]
        keys.extend(a+"_"+k for a in ARMS[:4] for k in ("material","brier"))
        def compare(x):
            q={}
            for a in ARMS:
                q[a+"_f1"]=f1(x[a+"_timed"],x[a+"_pred"],x[a+"_new"])
            for a,b,label in (("original","forward","forward"),("original","both","both"),
                              ("original","canonical","canonical"),("both","canonical","relabel"),
                              ("known_original","known_broad","known")):
                for k in ("position","velocity","last"):
                    q[label+"_"+k]=improvement(x[b+"_"+k],x[a+"_"+k])
                if label!="known":
                    for k in ("material","brier"):
                        q[label+"_"+k]=improvement(x[b+"_"+k],x[a+"_"+k])
                q[label+"_f1_gain"]=q[b+"_f1"]-q[a+"_f1"]
            return q
        m.calculate(keys,compare)
        obj=m.record()
        obj["wins"]={a:int((m.avg[a+"_position"].mean(0)<m.avg["original_position"].mean(0)).sum()) for a in ARMS[1:4]}
        print(panel,obj["wins"])
        for a in ARMS:
            print(a,*[round(obj["mean"].get(a+"_"+k,0),6) for k in ("position","material","brier")],
                  round(obj["paired"][a+"_f1"]["value"],6))
        out[panel]=obj
    out=roundjson(out)
    f=RESULT/"summaries/integration.json"
    if check:
        def equal(x,y):
            if isinstance(x,dict):
                assert set(x)==set(y)
                for k in x: equal(x[k],y[k])
            elif isinstance(x,(float,list)):
                assert np.allclose(x,y,rtol=1.e-8,atol=3.e-10)
            else: assert x==y
        equal(out,read(f))
    else:
        put(f,out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--source",type=Path)
    a=p.parse_args()
    if a.source: collect(a.source)
    evaluate(a.check)
