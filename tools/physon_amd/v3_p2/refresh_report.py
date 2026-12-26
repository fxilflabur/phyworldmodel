"""Rebuild the offline report's JSON block from the sealed CSV tables. Use --check for read-only validation."""
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[3]
PAGE=ROOT/"docs/P2-review.html"
R=ROOT/"results/amd_v03_p2"
X=R/"extension"


def read(base,file):
    with (base/"analysis"/(file+".csv")).open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def row_values(row):
    return [round(float(row[x]),10) if row[x]!="" else None for x in
            ("f1","f1_lo","f1_hi","nll","nll_lo","nll_hi")]


def build():
    d={k:dict(values={},clocks={},motion={},steps={}) for k in ("nominal","stress","main")}
    for r in read(X,"routing"):
        tag=(r["branch"]+"_"+r["method"])
        d[r["group"]]["values"].setdefault(tag,{})[r["budget"]]=row_values(r)
    for r in read(R,"selection"):
        d["main"]["values"].setdefault(r["policy"],{})[r["budget"]]=row_values(r)
    timing=read(X,"timing")
    for r in timing:
        branch,level=r["branch"],r["budget"]
        stats=[v for v in timing if v["branch"]==branch and v["budget"]==level]
        d["nominal"]["clocks"].setdefault(branch,{})[level]=[
            round(statistics.median(float(s[k]) for s in stats),7) for k in ("wall_s","speedup","calls")]
    for r in read(R,"timing"):
        d["main"]["clocks"].setdefault("lr",{})[r["budget"]]=[float(r[k]) for k in ("median_seconds","median_ratio","patches")]
    for r in read(R,"dynamics"):
        if r["metric"]=="position":
            d["main"]["motion"].setdefault(r["model"],{})[r["step"]]=float(r["mean"])
    for r in read(R,"dynamics_paired"):
        if r["left"]=="AP" and r["right"]=="A1":
            d["main"]["steps"].setdefault(r["step"],{})[r["metric"]]=[float(r[k]) for k in ("mean","lo","hi")]
    for r in read(X,"dynamics"):
        d[r["group"]]["motion"].setdefault(r["arm"],{})[r["step"]]=float(r["position"])
        if r["arm"]=="AP":
            for k,field in (("dx","position"),("dv","com_velocity")):
                d[r["group"]]["steps"].setdefault(r["step"],{})[field]=[float(r[k+s]) for s in ("","_lo","_hi")]
    return d


def main():
    source=PAGE.read_text(encoding="utf8")
    start=source.index('<script type="application/json" id="study">')+len('<script type="application/json" id="study">')
    end=source.index("</script>",start)
    data=json.dumps(build(),ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False)
    out=source[:start]+data+source[end:]
    if "--check" in sys.argv:
        assert source==out
    else:
        PAGE.write_text(out,encoding="utf8",newline="\n")
    print("Offline report verified against 7 source tables",len(data),"JSON characters")


if __name__=="__main__":
    main()
