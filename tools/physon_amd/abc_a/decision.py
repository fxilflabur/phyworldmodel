"""Independent source-based gates for position-controlled interventions."""
import csv,gzip
import numpy as np
from analysis_shared import load,digest,records,details,grid,crossed,events,stats,rel

NETWORKS=("base","masked","act")
ARMS=("none","fixed","cal",*NETWORKS)
BGS=("field","clamp")


def forks(path,phase):
    for job in details(path,phase):
        entry=job["fork"]
        p=path/"tables"/entry["table"]
        assert digest(p)==entry["sha"]
        with gzip.open(p,"rt") as f:
            block=list(csv.DictReader(f))
        assert len(block)==entry["rows"]
        yield from block


def arrays(items,arm,k,n):
    if arm in NETWORKS:
        return grid(items,k,n,2)
    # Analytic controls run once. Pair each common value with every seed.
    val=np.zeros(n)
    count=np.zeros(n,int)
    for r in items:
        i=int(r["case"])
        assert 0<=i<n and int(r["seed"])==0
        val[i]+=float(r[k])
        count[i]+=1
    assert (count==2).all()
    return np.broadcast_to((val/count)[:,None],(n,8))


def avg(rows,k,eligible=None):
    data=[float(z[k]) for z in rows if eligible is None or float(z[eligible])>0.]
    return float(np.mean(data)) if data else None


def effect(a,b,seed):
    c=crossed(a-b,2,seed)
    c.update(candidate=float(a.mean()),reference=float(b.mean()),relative=float(a.mean()/b.mean()-1))
    return c


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    outcomes=list(records(path,"a-confirm"))
    changes=list(forks(path,"a-confirm"))
    assert len(changes)==448*2*2*(8*3+3)
    assert len(outcomes)==4*len(changes)
    assert len({(r["split"],r["case"],r["seed"],r["arm"],r["origin"],r["bg"]) for r in changes})==len(changes)
    assert len({(r["split"],r["case"],r["seed"],r["arm"],r["origin"],r["bg"],r["action"]) for r in outcomes})==len(outcomes)
    result={}
    for bg in BGS:
        scores={}
        for split,n in (("test",256),("place",64),("width",64),("low",64)):
            fork=[r for r in changes if r["bg"]==bg and r["split"]==split]
            absolute=[r for r in outcomes if r["bg"]==bg and r["split"]==split]
            groups={arm:[r for r in fork if r["arm"]==arm] for arm in ARMS}
            y={arm:[r for r in absolute if r["arm"]==arm] for arm in ARMS}
            x={arm:arrays(groups[arm],arm,"response",n) for arm in ARMS}
            assert np.allclose(arrays(groups["act"],"act","amplitude",n),x["none"],rtol=.0002,atol=1e-7)
            table={}
            for arm in ARMS:
                r=groups[arm]
                xx=x[arm].mean(1)
                item=dict(response=float(xx.mean()),p95=float(np.quantile(xx,.95)),worst=float(xx.max()),
                          worst_id=int(xx.argmax()),amplitude=avg(r,"amplitude"),swapped=avg(r,"swapped"),
                          normalized=avg(r,"normalized","valid"),valid_fraction=avg(r,"valid"),
                          arrival_mae=avg(r,"arrival_diff","arrival_ok"),arrival_pairs=avg(r,"arrival_ok"),
                          arrival_miss=avg(r,"arrival_miss"),arrival_fp=avg(r,"arrival_fp"),
                          zone=avg(y[arm],"break_hit","exists"),has_break=avg(y[arm],"exists"),
                          time_mae=avg(y[arm],"when","time_valid"))
                if arm in NETWORKS:
                    item.update(stats(y[arm],n,8))
                else:
                    assert len(y[arm])==n*8
                    item.update(pos=avg(y[arm],"pos"),vel=avg(y[arm],"vel"))
                item["by_start"]={o:avg([q for q in r if q["origin"]==o],"response") for o in ("19","32")}
                item["by_action"]={a:{k:avg([q for q in y[arm] if q["action"]==a],k) for k in ("pos","vel","ke")}
                                   for a in ("load","unload","left","right")}
                table[arm]=item
            diff={arm:effect(x["act"],x[arm],cfg["rng"]) for arm in ("cal","base","masked")}
            scores[split]=dict(table=table,effects=diff)
        main=scores["test"]
        candidate,base=[main["table"][a] for a in ("act","base")]
        d=main["effects"]["cal"]
        low=scores["low"]["table"]["act"]
        checks=dict(effect=d["relative"]<=-.10,interval=d["corrected_hi"]<0,seeds=d["lower_seeds"]>=6,
                    position=rel(candidate,base,"pos")<=.02,velocity=rel(candidate,base,"vel")<=.02,
                    event=candidate["f1"]-base["f1"]>=-.01,low=low["fp"]==0)
        m=main["effects"]["masked"]
        result[bg]=dict(checks=checks,accepted=all(checks.values()),splits=scores,
                        isolated_benefit=m["corrected_hi"]<0 and m["lower_seeds"]>=6)
    return dict(accepted=all(r["accepted"] for r in result.values()),results=result)
