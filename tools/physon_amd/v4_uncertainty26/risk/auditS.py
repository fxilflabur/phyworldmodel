"""NumPy audit of the independently locked FT26S probability and choice panels."""
from pathlib import Path
import math
import sys
import gzip
import csv
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import verify26 as base
from verify26 import REPO,sha,read,compare,BOOT,PRIOR,columns,pick,tail,brier

RESULT=base.RESULT/"risk"
LOCK="04bb299e51f388133f94a5c576e5fecfb027267dc8da4897e4d20dfdce34a342"
NAMES=("H0","H1","H2","H3","FT26","FT26R","selected")


def check():
    for line in (RESULT/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest,name=line.split("  ",1)
        path=(RESULT/name).resolve()
        assert path.is_relative_to(RESULT) and sha(path)==digest
    assert sha(RESULT/"seal.json")==LOCK
    seal=read(RESULT/"seal.json")
    assert seal["parent"]==base.SEAL and seal["bootstrap"]==BOOT
    assert sha(RESULT/"selection.json")==seal["calibration"] and sha(RESULT/"inputs.json")==seal["inputs"]
    for name,digest in seal["source"].items():
        path=(REPO/"docs"/name if name.endswith(".md") else
              HERE/name if (HERE/name).is_file() else HERE.parent/name)
        assert sha_normalized(path)==digest,name
    for item in read(RESULT/"training.json"):
        assert len(item["history"])==26 and item["sha"]==seal["weights"][f'model_{item["seed"]}.pt']
        assert item["best"]==min(x["dev"] for x in item["history"])
        assert item["best"]==item["history"][item["selected"]-1]["dev"]
    proof=read(RESULT/"proof.json")
    assert {item["task"] for item in proof}=={"notch_0","notch_1","joint_0","joint_1"}
    for item in proof:
        assert item["seal"]==LOCK and [r["seed"] for r in item["reports"]]==seal["seeds"]
        for row in item["reports"]:
            assert row["violations"]==0 and row["budget"]<=1.e-4 and row["residual"]<=2.e-5
            assert row["direct_verified"]
    inputs=read(RESULT/"inputs.json")
    selection=read(RESULT/"selection.json")
    assert [sum(r["batch"] for r in rows.values()) for rows in (inputs["train"],inputs["dev"],selection["tune"])]==[4096,1024,1024]
    assert all(r["audit"]["violations"]==0 and r["audit"]["residual"]<=2.e-5 and r["audit"]["budget"]<=1.e-4
               for rows in (inputs["train"],inputs["dev"],selection["tune"]) for r in rows.values())
    opt=selection["event_grid"]
    assert min(opt["trials"],key=lambda r:r["conditional"])["alpha"]==seal["event_rule"]["alpha"]
    v=np.asarray(opt["matrix"])
    candidates=[PRIOR,np.ones(4)/4]
    for a in range(11):
        for b in range(11-a):
            for c in range(11-a-b):
                candidates.append(np.array([a,b,c,10-a-b-c])*.1)
    chosen=min(candidates,key=lambda w:w@v@w)
    assert np.allclose(chosen,seal["event_rule"]["fixed"])
    states=selection["state_grid"]
    assert min(states,key=lambda t:t["score"])["rule"]==seal["physical_rule"]
    compute=read(RESULT/"compute.json")
    for job in compute["jobs"]:
        assert job["rc"]==0 and job["gpu"] in (5,6) and job["samples"]
    return seal


def sha_normalized(path):
    import hashlib
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def load(name):
    schema=read(RESULT/"schema.json")
    with gzip.open(RESULT/(name+".csv.gz"),"rt",encoding="ascii") as f:
        assert next(csv.reader([f.readline()]))==columns(schema)
        raw=np.loadtxt(f,delimiter=",")
    assert raw.shape==(2048,len(columns(schema))) and np.isfinite(raw).all()
    ids=np.indices((8,128,2)).reshape(3,-1).T
    ids[:,0]+=101
    assert np.array_equal(raw[:,:3],ids)
    off=3
    data={}
    for k,dims in sorted(schema.items()):
        end=off+math.prod(dims)
        data[k]=raw[:,off:end].reshape(8,128,2,*dims)
        off=end
    return data


def choose(risk,rule):
    if rule is None:
        return np.full(risk.shape[:-2],2,dtype=np.int64)
    z=risk-risk[...,2:3,:]
    a,b,c=rule
    admissible=(z[...,0]<=b)&(z[...,3]<=a)
    value=(z*np.asarray([1.,c,c,.03])).sum(-1)
    allowed=np.where(admissible,value,np.inf)
    return np.where(allowed.min(-1)<0.,allowed.argmin(-1),2)


def ratios(samples):
    s=np.moveaxis(samples,-1,0)
    result=dict(prob_fixed=1.-s[0]/s[1],prob_prior=1.-s[0]/s[2],unconditional_fixed=1.-s[3]/s[4])
    for index,name in enumerate(NAMES[:-1]):
        i=5+6*index
        j=5+6*(len(NAMES)-1)
        result["f1_"+name]=2*s[j]/s[j+1]-2*s[i]/s[i+1]
        for k,key in enumerate(("position","dynamic","leakage","support")):
            result[key+"_"+name]=1.-s[j+2+k]/s[i+2+k]
    return result


def bootstrap(features,seed):
    z=np.stack(features,-1).mean(2)
    median=ratios(z.sum((0,1)))
    individual=ratios(z.sum(1))
    m,n,channels=z.shape
    rng=np.random.default_rng(seed)
    parts=[]
    for start in range(0,BOOT,500):
        a=rng.multinomial(m,np.full(m,1/m),size=500)
        b=rng.multinomial(n,np.full(n,1/n),size=500)
        w=(a[:,:,None]*b[:,None]).reshape(500,m*n).astype(np.float64)
        parts.append(w@z.reshape(m*n,channels))
    res=ratios(np.concatenate(parts))
    return {k:dict(estimate=float(v),ci=np.quantile(res[k],[.0125,.9875]).tolist(),
             seed_positive=int((individual[k]>0).sum()),per_seed=individual[k].tolist()) for k,v in median.items()}


def calculate(name,policy):
    d=load(name)
    assert np.all(d["tp"]<=d["same"]) and np.all(d["same"]<=np.minimum(d["truth"],d["pred"]))
    assert np.allclose(d["initial"]+d["earlier"]+d["dynamic"],d["leakage"])
    assert np.all(d["covered"]<=d["truth"][...,0])
    assert np.all(d["candidate_alive"]<=64)
    assert np.all(d["support"]+1.e-7>=d["hard"])
    for matrix in ("gram","unfiltered"):
        diff=d["truth"]+d["pred"]-2*d["same"]
        if matrix=="unfiltered":
            diff+=d["excluded"]
        assert np.array_equal(diff,d[matrix].diagonal(axis1=-1,axis2=-2))
        assert (np.linalg.eigvalsh(d[matrix])>=-1.e-7).all()
    indices={name:np.full(d["valid"].shape,i,dtype=np.int64) for i,name in enumerate(NAMES[:4])}
    indices.update(FT26=d["weights"].argmax(-1),FT26R=d["sharp"].argmax(-1),
                   selected=choose(d["risk"],policy["physical_rule"]))
    assert np.array_equal(d["choice"],indices["selected"])
    # Both panels have measurements. FT26S receipts keep optical costs and weights,
    # so validate the nonempty-observation formula directly without inventing ray counts.
    for field,t in (("weights",4.),("sharp",512.)):
        delta=d["costs"]-d["costs"].min(-1,keepdims=True)
        posterior=PRIOR*np.exp(-t*delta)
        posterior/=posterior.sum(-1,keepdims=True)
        assert np.allclose(d[field],posterior,rtol=2.e-6,atol=5.e-7)
        assert np.array_equal(d[field].argmax(-1),posterior.argmax(-1))
    weights=dict(fixed=np.asarray(policy["event_rule"]["fixed"]),prior=PRIOR,
                 optical=d["weights"],sharp=d["sharp"])
    probabilities={}
    features=[]
    for matrix,tag,den in (("gram","conditional","valid"),("unfiltered","all","total")):
        losses={k:brier(d[matrix],w) for k,w in weights.items()}
        scores=losses["fixed"]-d[tag+"_base"]+d[tag+"_new"]
        assert np.allclose(scores,d[tag+"_sse"],rtol=1.e-8,atol=1.e-8)
        assert (scores>=-1.e-8).all()
        losses["calibrated"]=scores
        for key,idx in indices.items():
            losses["hard_"+key]=pick(d[matrix].diagonal(axis1=-1,axis2=-2),idx)
        probabilities[tag]={k:float(v.sum()/d[den].sum()) for k,v in losses.items()}
        features.extend((scores,losses["fixed"]))
        if tag=="conditional":
            features.append(losses["prior"])
    states={}
    for key,idx in indices.items():
        fields=("position","dynamic","leakage","support","initial","earlier","hard","last","truth","tp","pred","same")
        q={k:pick(d[k],idx) for k in fields}
        measures={k:float(x.mean()) for k,x in q.items()}
        measures["f1"]=2*measures["tp"]/(measures["pred"]+measures["truth"])
        for k in ("tp","pred","truth","same"):
            measures[k]=int(q[k].sum())
        measures.update(counts=np.bincount(idx.ravel(),minlength=4).tolist(),
                     tail=tail(q["support"]),worse_H2=int((q["support"].mean(0)>1.05*d["support"][...,2].mean(0)).sum()),
                     worse_H0=int((q["support"].mean(0)>1.05*d["support"][...,0].mean(0)).sum()),
                     position_better_H2=int((q["position"].mean((0,2))<d["position"][...,2].mean((0,2))).sum()))
        states[key]=measures
        features.extend((q["tp"],q["truth"]+q["pred"],q["position"],q["dynamic"],q["leakage"],q["support"]))
    intervals=bootstrap(features,260791 if name=="notch" else 260792)
    def hit(key,margin):
        rec=intervals[key]
        return rec["estimate"]>=margin and rec["ci"][0]>0 and rec["seed_positive"]>=6
    prob=hit("prob_fixed",.05) and hit("prob_prior",.05) and intervals["unconditional_fixed"]["estimate"]>=0.
    z,h0,h2=states["selected"],states["H0"],states["H2"]
    switch=float(pick(d["different"],indices["selected"]).mean())
    def guard(ref):
        return z["tail"]<=1.05*ref["tail"] and z["support"]<=1.05*ref["support"]
    useful=(switch>=.05 and z["f1"]>=h2["f1"]-.005)
    if name=="notch":
        decision=(useful and hit("position_H2",.01) and hit("dynamic_H2",.05)
                  and z["leakage"]<=h2["leakage"] and guard(h2))
    else:
        decision=(useful and hit("dynamic_H0",.05) and hit("leakage_H0",.05)
                  and z["position"]<=1.03*h2["position"] and guard(h0))
    return dict(probabilities=probabilities,states=states,intervals=intervals,
                covered=int(d["covered"].sum()),all_events=int(d["truth"][...,0].sum()),
                switch=switch,probability_pass=bool(prob),decision_pass=bool(decision))


def summarize():
    policy=read(RESULT/"seal.json")
    a,b=[calculate(k,policy) for k in ("notch","joint")]
    return dict(notch=a,joint=b,checks=dict(S1=a["probability_pass"],S2=b["probability_pass"],
                S3=a["decision_pass"],S4=b["decision_pass"]),bootstrap=BOOT,seal=LOCK)


def main():
    check()
    out=summarize()
    compare(out,read(RESULT/"summary.json"))
    from associationS import association
    diagnostic={k:association(load(k),261511+j) for j,k in enumerate(("notch","joint"))}
    compare(diagnostic,read(RESULT/"association.json"))
    print("FT26S verified",out["checks"])


if __name__=="__main__":
    main()
