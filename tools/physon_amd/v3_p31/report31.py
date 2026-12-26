"""Export the Git-readable P3.1 aggregate tables into the offline interactive report."""
import csv
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[3]
R=ROOT/"results/amd_v03_p31"
PAGE=ROOT/"docs/P31-review.html"


def data():
    result={k:json.loads((R/p).read_text(encoding="utf8")) for k,p in [
        ("result","tables/summary.json"),("choice","choice.json"),("usage","account/usage.json")]}
    for key in ("rollout","history","action","timing","paired","training_curve","strata"):
        with (R/"tables"/(key+".csv")).open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        if key=="strata":
            rows=[v for v in rows if v["stratum"] in ("X","Y","biaxial","oblique","any_new","no_new")]
        for r in rows:
            for k,v in r.items():
                if k not in ("arm","metric","left","right","mode","intervention","stratum"):
                    r[k]=float(v) if v else None
        result[key]=rows
    return result


if __name__=="__main__":
    text=PAGE.read_text(encoding="utf8")
    tag='<script type="application/json" id="p31-data">'
    start=text.index(tag)+len(tag)
    end=text.index("</script>",start)
    payload=json.dumps(data(),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    assert "<" not in payload
    rendered=text[:start]+payload+text[end:]
    if "--check" in sys.argv:
        assert rendered==text
    else:
        PAGE.write_text(rendered,encoding="utf8",newline="\n")
    print("P3.1 report data OK",len(payload))
