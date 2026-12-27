"""Exercise the full no-evidence branch on dev without sharing any experimental labels."""
import torch
import numpy as np
from gate32 import R,digest,read
from routes20 import load_models,internal,motion
from families20 import family,geometry,probe_images,frames
from rig13 import ImageSet


def check(part,seed):
    assert seed==103 and part in ("A","B")
    opt=read(R/"strategy.json")["policy"]
    model=load_models(part,seed)
    geom=geometry(0)
    m,rig,cut=geom
    d=family(m,part,"dev",0,forward=part=="B",cut=cut)
    def none(series):
        return [ImageSet(f.step,torch.zeros_like(f.rgb),torch.zeros_like(f.z)) for f in series]
    survey=none(probe_images(rig,d,part,"dev",0))
    if part=="A":
        v=frames(rig,d,"dev",0)
        z=motion(model,d,(survey,{k:none(x) for k,x in v.items()}),opt)
        for c in ("still","kick"):
            for arm in ("fixed","always","threshold","change","coherent","instant","online"):
                y=z["values"][c+"_"+arm]
                np.testing.assert_array_equal(y,z["values"][c+"_off"])
                assert not y[:,z["columns"].index("ever")].any()
    else:
        z=internal(model,geom,d,survey,opt)
        for key in ("paired","field"):
            np.testing.assert_array_equal(z["values"][key],z["values"]["prior"])
        np.testing.assert_array_equal(z["extra"]["post"],z["values"]["field"][:,:z["extra"]["post"].shape[1]])
    return dict(part=part,seed=seed,source="dev",matched=True,empty=True,
                strategy=digest(R/"strategy.json"),work_units=64*z["forward"])
