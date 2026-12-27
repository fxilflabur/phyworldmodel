"""Render a self-contained result viewer from the exact matched rows saved in Git."""
from pathlib import Path
import argparse
import json
import csv
from statistics import mean

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
OUT=ROOT/"docs/FT-review.html"


def rows(stage,name):
    path=ROOT/"results"/("amd_v04_"+stage)/"tables"/(name+".csv")
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def export():
    seeds={}
    cuts={}
    stats=("pos","vel","f1","whole_pos","cross_f1")
    for rec in rows("confirm","seeds"):
        if rec["group"] not in {"nominal","stress"} or rec["h"]!="end":
            continue
        key=rec["group"],rec["name"]
        seeds.setdefault(key,{})[int(rec["seed"])]=[float(rec[k]) for k in stats]
    for item in rows("confirm","paired"):
        if item["left"] not in {"ft19","ft32"} or item["metric"] not in {"end","p16"}:
            continue
        g,a,b=(item[c] for c in ("group","left","right"))
        key="/".join([g,a[-2:],b])
        if item["metric"]=="p16":
            cuts.setdefault(key,{})["after"]=float(item["relative"])
            cuts[key]["valid"]=int(item["n"])
            continue
        s=int(item["seeds"])
        def matched(name):
            block=[seeds[g,name][seed] for seed in range(101,101+s)]
            return dict(values=list(map(mean,zip(*block))),pos=[row[0] for row in block])
        left,right=matched(a),matched(b)
        assert abs(left["values"][0]-float(item["estimate"]))<1.e-12
        assert abs(right["values"][0]-float(item["base"]))<1.e-12
        primary=g=="nominal" and b in {"risk19","hybrid32"}
        tag="975" if primary else ""
        cuts.setdefault(key,{}).update(ft=left,other=right,primary=primary,n=int(item["n"]),s=s,
                                       wins=int(item["wins"]),cases=int(item["families_better"]),
                                       delta=float(item["delta"]),change=float(item["relative"]),
                                       lo=float(item["both_lo"+tag]),hi=float(item["both_hi"+tag]))
    assert len(cuts)==29 and all("valid" in v and "ft" in v for v in cuts.values())
    def select(t,cols):
        return {k:float(t[k]) for k in cols.split()}
    perf={}
    for src in ("fast","memory"):
        for item in rows(src,"performance"):
            key="/".join([src,item["size"],item["origin"]])
            perf.setdefault(key,{})[item["variant"]]=select(item,"median p95 peak throughput vs_old memory_ratio")
    assert len(perf)==6
    hidden={}
    for stage in ("sensor","motion"):
        hidden[stage]={r["name"]:select(r,"pos vel f1 prec recall fp fn")
                       for r in rows(stage,"metrics") if r["group"]=="nominal" and r["h"]=="end"}
    def summary(stage):
        return json.loads((ROOT/f"results/amd_v04_{stage}/tables/summary.json").read_text(encoding="utf8"))
    return dict(cuts=cuts,perf=perf,hidden=hidden,main=summary("confirm")["primary"],
                controls={k:summary(k)["primary"] for k in hidden})


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    arg.add_argument("--replace",action="store_true")
    args=arg.parse_args()
    template=(SRC/"review.html").read_text(encoding="utf8")
    assert template.count("__REVIEW_DATA__")==1
    data=json.dumps(export(),separators=(",",":"),allow_nan=False)
    assert "<" not in data
    page=template.replace("__REVIEW_DATA__",data)
    if args.check:
        assert OUT.read_text(encoding="utf8")==page
    else:
        with OUT.open("w" if args.replace else "x",encoding="utf8",newline="\n") as f:
            f.write(page)
    print("PASS",OUT,"29 matched contrasts, 6 performance groups, 2 independent measurement studies")


if __name__=="__main__":
    main()
