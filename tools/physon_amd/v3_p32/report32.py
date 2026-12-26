"""Pack only non-identifying aggregate tables in the offline review page."""
import csv
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[3]
R=ROOT/"results/amd_v03_p32"
PAGE=ROOT/"docs/P32-review.html"


def selected(key):
    with (R/"tables"/(key+".csv")).open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    if key=="metrics":
        rows=[x for x in rows if x["group"]=="test" and (x["branch"] in ("record","write") or x["h"] in ("after16","end"))]
    if key=="paired":
        rows=[x for x in rows if x["metric"]=="pos" and (x["left"]=="write" and x["right"]=="record" or x["h"]=="after16")]
    if key=="event_time":
        rows=[x for x in rows if x["branch"] in ("record","write")]
    for z in rows:
        for k,v in z.items():
            if k not in ("arm","branch","group","metric","left","right","h","loading"):
                z[k]=float(v) if v else None
    return rows


def main():
    d={name:selected(name) for name in ("metrics","paired","event_time","timeline","denominators")}
    d.update(result=json.loads((R/"tables/summary.json").read_text(encoding="utf8")),
             usage=json.loads((R/"account/usage.json").read_text(encoding="utf8")))
    source=PAGE.read_text(encoding="utf8")
    tag='<script id="p32-data" type="application/json">'
    a=source.index(tag)+len(tag)
    b=source.index("</script>",a)
    payload=json.dumps(d,ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False)
    assert "<" not in payload
    content=source[:a]+payload+source[b:]
    if "--check" in sys.argv:
        assert source==content
    else:
        PAGE.write_text(content,encoding="utf8",newline="\n")
    print("PASS P3.2 report data",len(payload))


if __name__=="__main__":
    main()
