"""Make new, non-evaluation optical input samples in a separate CPU process."""
import os,sys
from pathlib import Path
import torch
import numpy as np
base=Path(os.environ["FT_ROOT"])
sys.path.insert(0,str(base/"bundles/b4a30f1e9c83e180"))
from frozen import RECEIPT,runtime,sha,save,write


def export(name,m,p,survey,packets,select):
    fields={k:v[:1] for k,v in p.items()}
    fields.update(shape=np.array(m.shape),mode=np.array(name))
    # The first three probe trials are the three axes belonging to the first observed specimen.
    for f in survey:
        fields[f"survey_{f.step}_rgb"]=f.rgb[:3]
        fields[f"survey_{f.step}_z"]=f.z[:3]
    for f in packets:
        fields[f"cam_{f.step}_rgb"]=f.rgb[select:select+1]
        fields[f"cam_{f.step}_z"]=f.z[select:select+1]
    f=RECEIPT/f"{name}.npz"
    save(f,fields)
    return dict(sha=sha(f),file=f.name,fields=sorted(fields),shape=m.shape,elements=m.n)


@torch.no_grad()
def main():
    app=runtime(101,"cpu")
    from motion_data import recorded
    from images_r import acquisition
    info={}
    for j,name in enumerate(("base","notch")):
        visible,reference=acquisition(app,"example",name,940+j,1)
        m,rig,p,survey,g,camera,pr,frames=visible
        info[name]=export(name,m,p,survey,frames,0)
        print("INPUT",name,info[name]["sha"],flush=True)
    m,rig,p,survey,_,_,frames=recorded(app,"demo","base",0,1)
    info["events"]=export("events",m,p,survey,frames,2)
    print("INPUT","events",info["events"]["sha"],flush=True)
    write(RECEIPT/"inputs.json",dict(named=info,has_actual_material=False,has_actual_gaps=False,has_free_trajectory=False))


if __name__=="__main__":
    main()
