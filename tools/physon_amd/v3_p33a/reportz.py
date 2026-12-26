"""Build the independent three-panel exploration from archived CSV files, no external resources."""
from pathlib import Path
import sys
import json
import csv

REPO=Path(__file__).resolve().parents[3]
PAGE=REPO/"docs/P3-evidence.html"


def extract(stage,file,fields,accept=lambda r:True):
    path=REPO/"results"/("amd_v03_p"+stage)/"tables"/(file+".csv")
    vals=[]
    def convert(v):
        if not v:
            return None
        if v in ("True","False"):
            return v=="True"
        try:
            return float(v)
        except ValueError:
            return v
    with path.open(encoding="utf8",newline="") as f:
        for row in csv.DictReader(f):
            if accept(row):
                vals.append({k:convert(row[k]) for k in fields.split()})
    return vals


def content():
    return dict(
        x=extract("32x","metrics","arm path h pos vel n f1",lambda z:z["h"] in ("after16","end") and
                  (z["path"].startswith("switch") or z["path"] in ("record","write","median"))),
        factors=extract("32x","shapley","arm h factor share mean lo hi",lambda z:z["h"] in ("after16","end")),
        twin=extract("32y","twins","origin visible xor distinct x_end_bound_mean"),
        y=extract("32y","metrics","arm origin path pos vel f1 fp fn",lambda z:z["group"]=="test" and z["h"]=="end" and z["arm"] in ("D","physics")),
        gate=extract("32y","gates","arm origin path motion joint relative_end cost16 f1_delta",lambda z:z["arm"]=="D"),
        field=extract("32y","material","origin condition future_covered measured_frac",lambda z:z["group"]=="test" and z["condition"]=="visible"),
        z=extract("33a","metrics","arm path pos f1 cross_f1 vel",lambda z:z["group"]=="test" and z["h"]=="end"),
        perf=extract("33a","performance","arm path median peak mean_reads time_ratio"),
        primary=extract("33a","primary","arm left right relative lo975 hi975 better"),
        verdict=extract("33a","decision","arm path quality cost replace")
    )


def main():
    start='<script id="proof" type="application/json">'
    source=PAGE.read_text(encoding="utf8")
    a=source.index(start)+len(start)
    b=source.index("</script>",a)
    blob=json.dumps(content(),ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    assert "<" not in blob
    packed=source[:a]+blob+source[b:]
    if "--check" in sys.argv:
        assert packed==source
    else:
        PAGE.write_text(packed,encoding="utf8",newline="\n")
    print("PASS cross-study report",len(blob),"data characters")


if __name__=="__main__":
    main()
