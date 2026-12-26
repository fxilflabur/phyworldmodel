"""Make a local interactive review of the four actual non-test demonstration predictions."""
from pathlib import Path
import argparse
import base64
import json
import numpy as np


def binary(z):
    return base64.b64encode(np.ascontiguousarray(z,dtype="<i2").tobytes()).decode("ascii")


def build(folder):
    with np.load(folder/"physon-ft"/"mesh.npz",allow_pickle=False) as m:
        xy=m["x0"]-m["x0"].mean(0)
        data=dict(src=binary(m["src"]),dst=binary(m["dst"]),mesh=binary(2*xy),scale=8192,paths={})
    raw={}
    for k in ("demo19","demo32","record19","ft1_demo19"):
        with np.load(folder/"examples"/(k+".npz"),allow_pickle=False) as z:
            assert not z["violations"].any()
            at=int(z["origin"])
            coords=z["x"][0]
            raw[k]=coords
            disp=np.rint((coords-xy)*8192)
            assert abs(disp).max()<32767
            first=z["first"][0]
            data["paths"][k]=dict(at=at,disp=binary(disp),first=binary(first),
                 events=int(((first>at*4)&(first<=256)).sum()),record=bool(z["record_only"]),
                 mean_speed=np.linalg.norm(z["v"][0],axis=-1).mean(1).tolist())
    for k,x in raw.items():
        baseline=raw["demo19"][-len(x):]
        data["paths"][k]["gap"]=np.linalg.norm(x-baseline,axis=-1).mean(1).tolist()
    return data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    template=Path(__file__).with_name("replay.html").read_text(encoding="utf8")
    payload=json.dumps(build(opts.folder),separators=(",",":"),allow_nan=False)
    assert template.count("__OBSERVED_DEMO__")==1 and "<" not in payload
    page=template.replace("__OBSERVED_DEMO__",payload)
    path=opts.folder/"physon-ft-replay.html"
    if opts.check:
        assert path.read_text(encoding="utf8")==page
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(page)
    print("PASS",path,len(payload))


if __name__=="__main__":
    main()
