"""Self-contained charts from the sealed aggregate records. No fine-grained labels."""
from pathlib import Path
import json
import csv
import sys

ROOT=Path(__file__).resolve().parents[3]
PAGE=ROOT/"docs/P3-replication.html"


def pick(stage,name,keys,allowed=lambda row:True):
    with (ROOT/f"results/amd_v03_p33{stage}/tables/{name}.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    def value(k,v):
        if k in ("path","left","right","metric","h"):
            return v
        if v in ("True","False"):
            return v=="True"
        return float(v) if v else None
    return [{k:value(k,z[k]) for k in keys.split()} for z in rows if allowed(z)]


def main():
    pair=pick("r","paired","left right h metric n estimate base delta relative wins family_wins primary both_lo both_hi both_lo975 both_hi975 cases_lo cases_hi seeds_lo seeds_hi",lambda z:z["h"]!="before")
    data=dict(pairs=pair,rep=pick("r","gates","path support constraints replicated f1_change time_ratio"),
              seeds=pick("r","seeds","seed path h pos vel",lambda z:z["group"]=="test" and z["h"]!="before"),
              full=pick("r","metrics","path pos vel f1 whole_pos",lambda z:z["group"]=="test" and z["h"]=="end"),
              times=pick("r","performance","path median peak"),
              budget=pick("b","metrics","path pos vel f1",lambda z:z["group"]=="test" and z["h"]=="end"),
              costs=pick("b","performance","path median quota time_ratio"))
    src=PAGE.read_text(encoding="utf8")
    tag='<script id="experiment" type="application/json">'
    a=src.index(tag)+len(tag)
    b=src.index("</script>",a)
    content=json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    assert "<" not in content
    packed=src[:a]+content+src[b:]
    if "--check" in sys.argv:
        assert src==packed
    else:
        PAGE.write_text(packed,encoding="utf8",newline="\n")
    print("PASS independent replication page",len(content))


if __name__=="__main__":
    main()
