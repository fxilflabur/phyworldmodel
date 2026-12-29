"""Paired inference for the post-hoc, independent material-order factorial check."""
from pathlib import Path
import argparse,numpy as np
from panels import ROOT,HERE,RESULT,read,put,sha,write_csv,fetch
from statistics23 import Paired,improvement,roundjson,f1
LOCK_O="774ea3e074d35b0284160013701d677143f0724b678b1055c416459d08e243f4"
ARMS=("old","old_sorted","new","new_sorted")


def validate(d):
    lock=read(RESULT/"order_lock.json")
    assert sha(RESULT/"order_lock.json")==LOCK_O and lock["arms"]==list(ARMS)
    assert lock["source"]==sha(HERE/"factor_order.py")
    assert lock["protocol"]==sha(ROOT/"docs/FT10C-order-control.md")
    assert lock["starts"]==[4096,4128] and lock["n"]==32
    assert all(np.array_equal(d[k+"_new"],d["old_new"]) for k in ARMS)
    assert all(v.shape==(8,64,2) and np.isfinite(v).all() for v in d.values())


def collect(folder):
    z=read(folder/"index.json")
    assert z["lock"]==LOCK_O and len(z["rows"])==2
    data=[]
    for r in z["rows"]:
        file=folder/r["name"]
        assert sha(file)==r["sha"] and r["start"]==4096+len(data)*32
        assert max(r["max_residual"],r["probe"],r["reference"])<=2.e-5
        with np.load(file,allow_pickle=False) as f:
            q={k:f[k].astype(float) for k in f.files}
            assert all(v.shape==(8,64) for v in q.values())
            data.append(q)
    d={k:np.concatenate([row[k] for row in data],1).reshape(8,64,2) for k in data[0]}
    validate(d)
    write_csv("order","cross",d)
    put(RESULT/"proof/order.json",z)


def evaluate(check):
    d=fetch("order","cross")
    validate(d)
    m=Paired(d,"order.cross")
    keys=[a+"_"+k for a in ARMS for k in ("position","material","brier","new","pred","timed")]
    def compare(x):
        q={}
        for arm in ARMS:
            q[arm+"_f1"]=f1(x[arm+"_timed"],x[arm+"_pred"],x[arm+"_new"])
        a,b,c,d=[x[k+"_position"] for k in ARMS]
        q.update(order_original=improvement(b,a),order_broad=improvement(d,c),
                 material_raw=improvement(c,a),material_ordered=improvement(d,b),
                 both=improvement(d,a),combined_abs=a-d,
                 order_abs=.5*((a-b)+(c-d)),material_abs=.5*((a-c)+(b-d)),
                 interaction=(c-d)-(a-b),f1_new=q["new_sorted_f1"]-q["old_sorted_f1"])
        return q
    m.calculate(keys,compare)
    out=roundjson(m.record())
    assert abs(out["paired"]["material_abs"]["value"]+out["paired"]["order_abs"]["value"]-out["paired"]["combined_abs"]["value"])<2.e-9
    dest=RESULT/"summaries/order.json"
    if check:
        expected=read(dest)
        for k,v in out["mean"].items():
            assert abs(v-expected["mean"][k])<5.e-9
        for k,row in out["paired"].items():
            for name,val in row.items():
                assert np.allclose(val,expected["paired"][k][name],rtol=1.e-8,atol=4.e-10)
    else:
        put(dest,out)
    for arm in ARMS:
        print(arm,*[round(out["mean"][arm+"_"+k],7) for k in ("position","material","brier")],out["paired"][arm+"_f1"]["value"])
    for key,v in out["paired"].items():
        if not key.endswith("_f1"):
            print(key,v["value"],v["lo"],v["hi"],v["favorable_seeds"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--source",type=Path)
    a=p.parse_args()
    if a.source: collect(a.source)
    evaluate(a.check)
