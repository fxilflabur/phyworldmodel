"""Post-hoc consolidation of unchanged baseline effects. No privileged diagnostic panel."""
from pathlib import Path
import hashlib
import csv
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
RESULTS=ROOT/"results"
HERE=RESULTS/"amd_v03_p33b"
OUT=HERE/"replications"
STUDIES=(("32",256,1190000,"RDT"),("32y",256,1390000,"RDT"),("33a",256,1490000,"RD"),("33b",512,1590000,"D"))
EVENTS=("after8","after16","end")
DRAWS=20000
RNG=2026123335


def csv_rows(f):
    with f.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def slug(stage):
    return RESULTS/("amd_v03_p"+stage)


def extract(stage,n,start,arms):
    root=slug(stage)
    qname={"32":"panel","32y":"frozen","33a":"seal","33b":"seal"}[stage]
    book=json.loads((root/(qname+".json")).read_text(encoding="utf8"))
    assert (book["first_seed"] if stage=="32" else book["starts"][0])==start
    parent=slug("32")/"freeze.json"
    current=hashlib.sha256(parent.read_bytes()).hexdigest()
    if stage=="32":
        assert current==book["freeze_hash"]
    if stage=="32y":
        assert book["xplan"]==hashlib.sha256((slug("32x")/"xplan.json").read_bytes()).hexdigest()
        assert json.loads((slug("32x")/"xplan.json").read_text(encoding="utf8"))["parent"]==current
    if stage=="33a":
        assert book["parent"]==current
    if stage=="33b":
        assert book["parent"]==hashlib.sha256((slug("33a")/"seal.json").read_bytes()).hexdigest()
    name="paired_families" if stage=="32" else "family_pos"
    family=csv_rows(root/f"tables/{name}.csv")
    metrics=csv_rows(root/"tables/metrics.csv")
    panel={}
    for a in arms:
        for h in EVENTS:
            def retain(r):
                return r.get("arm","D")==a and r["h"]==h and r.get("origin","19")=="19" and r.get("group","test")=="test"
            col="write" if stage in ("32","32y") else "A0"
            rows=list(filter(retain,family))
            assert len(rows)==n and [int(t["family"]) for t in rows]==list(range(n))
            valid=np.array([bool(int(t.get("valid",1))) for t in rows])
            pair=np.array([[float(t[k]) for k in ("record",col)] for t in rows])
            reference=[next(t for t in metrics if retain(t) and t.get("path",t.get("branch"))==k) for k in ("record",col)]
            assert all(int(t["n"])==int(valid.sum()) for t in reference)
            np.testing.assert_allclose(pair[valid].mean(0),[float(t["pos"]) for t in reference],rtol=1.e-8)
            velocity=np.array([float(t["vel"]) for t in reference])
            panel[a,h]=(pair,valid,velocity)
    return panel


def combine(series):
    rows=[]
    independent=[]
    for a in "RDT":
        for h in EVENTS:
            for restrict in (False,True):
                keys=[s for s,n,b,ar in STUDIES if a in ar and (not restrict or len(ar)==3)]
                if a=="T" and restrict:
                    continue
                rng=np.random.default_rng(RNG)
                draws=[]
                pairs=[]
                speed=[]
                signed=[]
                for s in keys:
                    p,mask,v=series[s][a,h]
                    filtered=p[mask]
                    count=len(filtered)
                    gap=filtered[:,1]-filtered[:,0]
                    # Keep each panel's valid count fixed, paired methods on common indices.
                    estimates=[]
                    for first in range(0,DRAWS,500):
                        ids=rng.integers(0,count,(min(500,DRAWS-first),count))
                        estimates.append(gap[ids].sum(1))
                    draws.append(np.concatenate(estimates))
                    pairs.append(filtered)
                    speed.append(v*count)
                    signed.append(gap.mean())
                    if not restrict:
                        independent.append(dict(stage=s,arm=a,h=h,n=count,delta=gap.mean(),
                                                relative=gap.mean()/filtered[:,0].mean(),record=filtered[:,0].mean(),
                                                write=filtered[:,1].mean(),speed_record=v[0],speed_write=v[1]))
                all_pairs=np.concatenate(pairs)
                n=len(all_pairs)
                diff=all_pairs[:,1]-all_pairs[:,0]
                x,y=all_pairs.mean(0)
                u,v=np.sum(speed,axis=0)/n
                lo,hi=np.quantile(np.sum(draws,axis=0)/n,[.025,.975])
                rows.append(dict(arm=a,h=h,scope="common" if restrict else "available",panels="+".join(keys),
                                 n=n,record=x,write=y,delta=y-x,relative=(y-x)/x,lo=lo,hi=hi,
                                 improved=int((diff<0).sum()),panels_improved=sum(x<0 for x in signed),
                                 velocity_record=u,velocity_write=v,velocity_change=(v-u)/u))
    return rows,independent


def save(name,rows,check):
    import io
    text=io.StringIO(newline="")
    w=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path=OUT/(name+".csv")
    if check:
        actual=csv_rows(path)
        assert len(actual)==len(rows)
        for item,desired in zip(actual,rows):
            for key,v in desired.items():
                if isinstance(v,str):
                    assert item[key]==v
                else:
                    np.testing.assert_allclose(float(item[key]),v,atol=1.e-12)
    else:
        with path.open("xb") as stream:
            stream.write(text.getvalue().encode("utf8"))


def main(check=False):
    series={s:extract(s,n,b,a) for s,n,b,a in STUDIES}
    all_ids=[j for _,n,b,_ in STUDIES for j in range(b,b+n)]
    assert len(all_ids)==len(set(all_ids))==1280
    effects,panels=combine(series)
    if not check:
        OUT.mkdir()
    save("effects",effects,check)
    save("panels",panels,check)
    print("PASS pooled checks:",len(effects),"contrasts",len(panels),"within-panel estimates")


if __name__=="__main__":
    main("--check" in sys.argv)
