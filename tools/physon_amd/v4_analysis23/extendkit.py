"""Append a public assay and the integrated API. Verify every byte of the previous package."""
import sys,os,hashlib,zipfile,json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(os.environ["FT_ROOT"])
OUT=Path(os.environ["FT_RECEIPT"])
sys.path.insert(0,str(ROOT/"bundles/6a34fbaaa5ff77f4"))
import bridge
from common import runtime,save,sha,write


@torch.no_grad()
def main():
    app=runtime(101,"cpu")
    (m,rig,p,survey),_=bridge.acquire(app,"cross",732,1,False)
    values={name:v[:1] for name,v in p.items()}
    values.update(shape=np.array(m.shape))
    for im in survey:
        values[f"survey_{im.step}_rgb"]=im.rgb[:3]
        values[f"survey_{im.step}_z"]=im.z[:3]
    sample=OUT/"material_order.npz"
    save(sample,values)
    source=ROOT/"records/runtime23/physon-ft21-23-runtime.zip"
    assert sha(source)=="c5d4ecfd26fa5f30b6cebad3d9a1b582077c971495a7ab638dbe900d89957bd8"
    out=OUT/"physon-ft21-23-integrated.zip"
    folder="physon-continuity/"
    with zipfile.ZipFile(source) as raw,zipfile.ZipFile(out,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as target:
        index=json.loads(raw.read(folder+"inventory.json"))
        assert len(index)==818
        for name,h in index.items():
            data=raw.read(folder+name)
            assert hashlib.sha256(data).hexdigest()==h
            target.writestr(folder+name,data)
        for name,src in (("transfer23.py",Path(__file__).parent/"transfer23.py"),("inputs/material_order.npz",sample)):
            target.write(src,folder+name)
            index[name]=sha(src)
        target.writestr(folder+"inventory.json",json.dumps(index,indent=2,sort_keys=True)+"\n")
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
    print("EXTENDED",len(index),sha(out),out.stat().st_size,flush=True)


if __name__=="__main__":
    main()
