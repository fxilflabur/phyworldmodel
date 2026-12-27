"""Quantize a single labelled development replay for offline display. No model weights."""
import argparse, hashlib
from pathlib import Path
import base64
import json
import numpy as np
from analysis_shared import load,digest

ROOT=Path(__file__).resolve().parents[3]
folder=ROOT/"results"/"abc_a_delivery"


def render(src):
    assert digest(src)==load(ROOT/"results/abc_a/records/a-demo/demo_101.json")["result"]["sha"]
    with np.load(src,allow_pickle=False) as z:
        ref=z["ref0"]
        assert np.array_equal(ref,np.array([(i-19.5,j-19.5) for i in range(40) for j in range(40)]))
        a,b=z["src"],z["dst"]
        data=bytearray()
        for mode in ("act","truth"):
            for action in ("load","unload","left","right"):
                x=z[mode+"_"+action+"_x"]
                assert x.shape==(33,1600,2)
                assert np.array_equal(x[0],z["truth_load_x"][0])
                first=z[mode+"_"+action+"_first"]
                for j,points in enumerate(x):
                    new=(first>76)&(first<=76+4*j)
                    diff=np.rint((points-ref)*4096.)
                    assert np.abs(diff).max()<32767
                    degree=np.bincount(np.hstack([a[new],b[new]]),minlength=1600)
                    assert degree.max()<=20
                    data.extend(diff.astype("<i2").tobytes())
                    data.extend(degree.astype("u1").tobytes())
                    assert degree.sum()==2*new.sum()
    return base64.b64encode(data).decode("ascii")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    text=render(args.path)
    with np.load(args.path,allow_pickle=False) as z:
        centres=[int(np.flatnonzero(z[k+"_patch"])[4]) for k in ("left","right")]
    g=folder/"centres.json"
    if args.check:
        assert centres==json.loads(g.read_text(encoding="utf-8"))
    elif not g.exists():
        g.write_text(json.dumps(centres)+"\n",encoding="utf-8")
    f=folder/"motion.b64"
    if args.check:
        html=(ROOT/"docs/ABC-A-review.html").read_text(encoding="utf-8")
        assert ('"replay":"'+text+'"') in html
    else:
        folder.mkdir(exist_ok=True)
        if f.exists():assert f.read_text(encoding="ascii").strip()==text
        else:
            with f.open("x",encoding="ascii",newline="\n") as file:file.write(text+"\n")
        check=folder/"motion.sha256"
        if check.exists():
            assert check.read_text().strip()==hashlib.sha256(text.encode("ascii")).hexdigest()
        else:
            with check.open("x",encoding="ascii",newline="\n") as file:
                file.write(hashlib.sha256(text.encode("ascii")).hexdigest()+"\n")
    print("REPLAY",len(text),hashlib.sha256(text.encode("ascii")).hexdigest())
