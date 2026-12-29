"""FT25M sidecar. A genuine FT24 checkpoint contains current state, not the nine older poses."""
import numpy as np
import torch
from model25 import DATES


def sidecar(record,w,net):
    from transfer20 import checksum
    from memory22 import model_hash
    from common import numpy
    if w.step!=80:
        raise ValueError("no observations after the transfer instant")
    data = dict(version=np.array("ft25m-1"),frames=np.array(DATES[:-1]),source=record["digest"].copy(),
                operator=np.array(model_hash(net)))
    for j,field in enumerate(("x","v")):
        data[field] = numpy(torch.stack([w.frames[t][j][:,:w.m.bound] for t in DATES[:-1]],1))
    data["digest"] = np.array(checksum(data))
    return data


def restore(app,net,record,history):
    from transfer20 import checksum
    from memory22 import model_hash
    from bridge25 import restore80
    from refine22 import SplitMesh
    if set(history)!={"version","frames","source","operator","x","v","digest"}:
        raise ValueError("unexpected field in sidecar")
    if (str(history["version"])!="ft25m-1" or history["source"]!=record["digest"]
            or not np.array_equal(history["frames"],DATES[:-1]) or history["operator"]!=model_hash(net)
            or str(history["digest"])!=checksum(history)):
        raise ValueError("invalid causal history")
    m,p,est,w = restore80(app,record)
    for q in (history["x"],history["v"]):
        if q.shape!=(len(w.x),9,m.bound,3) or q.dtype!=np.float32 or not np.isfinite(q).all():
            raise ValueError("unexpected pose history")
    w.frames[0] = p["x"],p["v"],w.init
    for i,t in enumerate(DATES[:-1]):
        w.frames[t] = (torch.as_tensor(history["x"][:,i],device=m.device),
                       torch.as_tensor(history["v"][:,i],device=m.device),None)
    return SplitMesh(m),p,est,w


def lift_state(net,g,p,est,w):
    from transfer25 import lift
    from lift_m import proposal
    return lift(g,w,proposal(net,g,p,est,w))
