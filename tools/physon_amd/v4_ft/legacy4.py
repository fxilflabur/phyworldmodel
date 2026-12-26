"""Evaluation-only adapter to the pre-migration snapshot. Never imported by the FT network."""
import torch
import core32 as C
from gate32 import digest,read
from inputs4 import PARENT,PR,SR

NAMES=("record19","A019","risk19","A032","hybrid32")


def restore_old(m,seed,device="cuda"):
    from model31 import TemporalAP
    from spatial import Spatial,attach
    from heads32 import Elastic,Hazard
    from run32 import configure
    configure()
    attach(m)
    f=PR/"records/seal.json"
    assert digest(f)==PARENT
    lock=read(f)
    assert seed in lock["seeds"]
    def checked(key,suffix):
        p=SR/f"models/{key}_{seed}.{suffix}"
        assert digest(p)==lock["weights"][p.name]
        return p
    d=TemporalAP("D")
    d.load_state_dict(C.pack(checked("D","pt")))
    old=C.pack(checked("heads","pt"))
    models=[d]
    for key,layer in (("elastic",Elastic()),("event",Hazard()),("A3",Spatial("A3"))):
        layer.load_state_dict(old[key])
        models.append(layer)
    cfg=read(checked("settings","json"))
    return tuple(net.eval().requires_grad_(False).to(device) for net in models),cfg["settings"],cfg["release"]


@torch.no_grad()
def predict_old(m,model,view,name,stop=256):
    assert name in NAMES
    from evaluate_r import simulate
    layers,policy,beta=model
    return simulate(m,layers,view,policy,beta,name,stop=stop)
