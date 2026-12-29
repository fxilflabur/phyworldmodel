"""Count-matched damage permutations and independent model-weight sensitivity checks."""
import argparse
from pathlib import Path
import numpy as np
from panels import RESULT,put,read,sha
from statistics23 import roundjson


def inspect(folder):
    doc=read(folder/"evidence.json")
    assert doc["output"]==sha(folder/"matched.npz")
    assert doc["source"]==sha(Path(__file__).parent/"topology22.py")
    assert doc["inputs"]==[sha(folder/f"glass{f}.npz") for f in (1,2,4)]
    assert doc["paths"]==396
    d=dict(np.load(folder/"matched.npz",allow_pickle=False))
    assert d["seeds"].tolist()==list(range(101,109))+[0]
    assert d["first"].shape[:3]==(9,2,22)
    assert (d["new"]==(d["first"]>0).sum(3)).all()
    assert (d["exterior"]<=d["new"]).all()
    assert (d["new"]>=0).all() and (d["onset"]>0).all()
    assert np.array_equal(d["prior"],np.unique(d["prior"],axis=0)) or len(np.unique(d["prior"],axis=0))==22
    raw=np.load(folder/"source.npz")
    a,b,core=raw["a"],raw["b"],raw["core"]
    region=b<245
    xyz=raw["x"][0]
    rim=np.abs(xyz[:,:2]).max(1)>2.9
    kind=(core[a].astype(int)+core[b].astype(int))*100+(rim[a].astype(int)+rim[b].astype(int))*10
    kind+=np.rint(np.sum((xyz[a]-xyz[b])**2,1)).astype(int)
    for j in range(6,22):
        first,other=[np.bincount(kind[region&~d["prior"][v]],minlength=224) for v in (1,j)]
        assert np.array_equal(first,other)
    assert np.array_equal(d["prior"][1]&region,np.load(folder/"glass1.npz")["live"][0]&region)
    assert np.isfinite(d["equal_lower"]).all()
    assert (d["old"][:,:,1]==203).all() and (d["old"][:,:,6:]==203).all()
    # Independently recompute the identical-geometry lower bound from the two full tracks.
    s=np.load(folder/"second.npz")
    summary=dict(paths=doc["paths"],sources=doc,heights={})
    for j,h in enumerate(("4.4536","5.5")):
        i=4+4*j
        z=s["x"]
        assert np.array_equal(z[0,i+2],z[0,i+1])
        gap=np.linalg.norm(z[1:,i+2,:245]-z[1:,i+1,:245],axis=-1)
        lower=gap.mean()*.5
        groups=d["new"][:8,j]
        intact=groups[:,0]
        release=groups[:,1]
        masks=groups[:,6:]
        delta=release-intact
        summary["heights"][h]=dict(intact=intact.tolist(),release=release.tolist(),nonzero=(delta!=0).sum(),
             larger=(delta>0).sum(),difference=delta.tolist(),mask_mean_by_seed=masks.mean(1).tolist(),
             mask_mean=masks.mean(),mask_low=int(masks.min()),mask_high=int(masks.max()),
             real_over_random_mean=(release>masks.mean(1)).sum(),
             real_over_random_max=(release>masks.max(1)).sum(),
             detached=d["detached"][0,j].tolist(),
             lower_original=lower,lower_each=d["equal_lower"][:8,j,1].tolist(),
             lower_last=gap[-1].mean()*.5,
             all_dt_above=(groups[:,1:4]>intact[:,None]).sum(),
             dt_half=groups[:,2].tolist(),dt_quarter=groups[:,3].tolist(),
             new_outer=d["exterior"][:8,j,:2].tolist(),analytic=d["new"][8,j,:6].tolist(),
             analytic_outer=d["exterior"][8,j,:6].tolist(),analytic_random=d["new"][8,j,6:].mean(),
             replay=int(release[0])-int((s["prior"][i+2]&(s["first"][i+2]>0.)&region).sum()))
    return roundjson(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    q=inspect(a.folder)
    put(RESULT/"topology_audit.json",q,a.check)
    print(q["heights"])
