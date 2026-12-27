"""Finite disjoint control selection and pre-confirmation source lock."""
import csv,gzip
from statistics import fmean
from trial import read,digest,RECORD,BASE,SEEDS,STEPS,lock,utc,source,dump

def load(part,phase,n):
    rows=[]
    q=read(RECORD/phase/"queue.json")
    assert len(q["jobs"])==n and all(t["status"]=="done" for t in q["jobs"])
    assert all(c==0 for c in q["codes"].values())
    for j in range(n):
        r=read(RECORD/phase/f"{part}_{j}.json")["result"]
        p=RECORD/"tables"/r["table"]
        assert digest(p)==r["sha"]
        with gzip.open(p,"rt") as f:
            data=list(csv.DictReader(f))
            assert len(data)==r["rows"]
            rows.extend(data)
    return rows


def summarize(data,arm,origin):
    vals=[]
    for seed in (101,102):
        subset=[r for r in data if r["arm"]==arm and int(r["origin"])==origin and int(r["seed"])==seed]
        assert len(subset)==64 and {int(v["case"]) for v in subset}==set(range(64))
        row={k:fmean(float(r[k]) for r in subset) for k in ("pos","vel","ke","tp","fp","fn")}
        row["f1"]=2*row["tp"]/(2*row["tp"]+row["fp"]+row["fn"])
        vals.append(row)
    return {k:fmean(v[k] for v in vals) for k in vals[0]}


def choose(data):
    table={}
    chosen={}
    for origin in (19,32):
        baseline=summarize(data,"auto",origin)
        options={}
        for arm in sorted({r["arm"] for r in data}-{"auto"}):
            v=summarize(data,arm,origin)
            v["failures"]=sum([v["pos"]>baseline["pos"]*1.02,v["ke"]>baseline["ke"],v["f1"]<baseline["f1"]-.01])
            options[arm]=v
        chosen[str(origin)]=min(options,key=lambda k:(options[k]["failures"],options[k]["vel"],k))
        table[str(origin)]={"auto":baseline,**options}
    return chosen,table


def main():
    hist=load("diag","b-diag",4)
    assert all(float(d["vel"])==0. and float(d["pos"])==0. for d in hist if d["arm"]=="111")
    panel=load("cal","b-cal",4)
    chosen,table=choose(panel)
    limits=read(BASE/"manifest.json")["controls"]["ft2"]
    cfg=dict(chosen=chosen,limits={str(s):{str(t):limits[str(s)][str(t)]["limit"] for t in STEPS} for s in SEEDS},
             batch=64,units=256,controls=64,bootstrap=50000,rng=42190123)
    for origin,arm in chosen.items():
        print(origin,arm,table[origin][arm],"baseline",table[origin]["auto"])
    cfg["selection"]=dump(RECORD/"selection.json",dict(at=utc(),table=table,chosen=chosen))
    print("SEAL",lock({},cfg))


if __name__=="__main__":main()
