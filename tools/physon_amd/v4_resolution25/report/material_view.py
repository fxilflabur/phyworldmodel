"""Offline paired renderer. Only recorded positions from extracted, CPU-tested models."""
from pathlib import Path
import sys,json
from show25 import load,blob
import numpy as np


def dataset(folder,mode):
    d = load(folder/("cpu-bridge-"+mode+".npz"))
    old,count = int(d["old"]),int(d["after"])
    n = d["mass"].shape[1] if "mass" in d else d["M_x"].shape[2]
    a,b,parent = d["a"],d["b"],d["parent"]
    edge = len(np.unique(parent))
    mid_parent = np.flatnonzero(d["rest"][:edge]<.99)
    mid_a = a[mid_parent]
    mid_b = b[edge:]
    assert len(mid_a)==len(mid_b) and np.array_equal(parent[edge:],mid_parent)
    result = dict(old=old,after=count,n=n,a=blob(a,"<u2"),b=blob(b,"<u2"),rest=blob(d["rest"],"<f4"),
                  parent=blob(parent,"<u2"),samples=[])
    for j,x0 in enumerate(d["initial"]):
        axes = x0[[25,5,1]]-x0[0]
        def composition(prefix):
            q = np.eye(len(d["table"][j]))[d[prefix+"shell"][j].clip(min=0)]
            q[d["core"]] = d[prefix+"prob"][j]
            data = q@d[prefix+"table"][j]
            return np.concatenate((data[:old],.5*(data[mid_a]+data[mid_b]),data[old:]))
        values = composition("")
        assert np.allclose(values,composition("renamed_"),atol=1.e-7)
        item = dict(properties=blob(values,"<f4"),table=d["table"][j].tolist(),order=d["order"][j].tolist())
        for branch in ("B","M","R"):
            x = np.concatenate((d[branch+"_state_x"][j,None],d[branch+"_x"][j]),axis=0)
            item[branch] = dict(x=blob(x@axes.T,"<f4"),first=blob(d[branch+"_first"][j],"u1"))
        assert item["R"]==item["M"]
        result["samples"].append(item)
    return result


def main(raw,archive):
    data = {case:dataset(raw,case) for case in ("trio","quad","long")}
    html = Path(__file__).with_name("material_view.html").read_text(encoding="utf8")
    target = archive/"FT25M-bridge.html"
    target.write_bytes(html.replace("__DATA__",json.dumps(data,separators=(",",":"))).encode())
    print(target.name,target.stat().st_size)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
