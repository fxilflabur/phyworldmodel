"""Package actual showcase coordinates and force ledgers in a standalone offline viewer."""
import argparse
import base64
import json
from pathlib import Path
import numpy as np


def packed(v,dtype):
    raw=np.ascontiguousarray(v,dtype=dtype).tobytes()
    return base64.b64encode(raw).decode("ascii")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    with np.load(args.source,allow_pickle=False) as f:
        assert str(f["version"])=="ft26-show-v1"
        obj={name:f[name].tolist() for name in ("index","weights","sharp","a","b","xyz","ids","body","hidden")}
        for label in ("free","pulse"):
            # Rigid rotation into specimen coordinates at t=0. No registration at later times.
            x=np.einsum("batij,bkj->batik",f[label+"_x"],f["axes"])
            assert x.shape==(4,5,41,231,3)
            values=dict(x=packed(x,"<f4"),first=packed(f[label+"_first"],"u1"))
            for field in ("wrong","support"):
                values[field]=packed(f[label+"_"+field],"<f4")
            values["scores"]={name.split("_stat_")[1]:f[name].tolist()
                              for name in f.files if name.startswith(label+"_stat_")}
            obj[label]=values
    template=Path(__file__).with_name("lab26.html").read_text(encoding="utf8")
    result=template.replace("/*DATA26*/",json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    assert result!=template
    args.out.write_text(result,encoding="utf8")
    print(args.out.name,args.out.stat().st_size)


if __name__=="__main__":
    main()
