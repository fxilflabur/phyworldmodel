"""Endpoint assessment on fully paired event streams without privileged sensor metadata."""
import torch,numpy as np
from parent_s import ROOT,read,numpy
from stream21 import Live
from guard_s import Guarded
from recheck21 import paired
from motion_data import repeats
from sense_s import init
from assess21 import motion


def evaluate(app,primary,modified,settings,acquired):
    visible,times,truth,changed=acquired
    m,rig,_,_,images=visible
    p,z=init(app,visible)
    config=read(ROOT/"records/controls_repeat/repeat.json")
    reference=Live(app,m,rig,p,z,primary,config["learned"][0],config["gain"])
    adapted=Guarded(app,m,rig,p,z,primary,modified,settings)
    for image in images:
        reference.push(image)
        adapted.push(image)
    outputs=[]
    metrics={}
    for name,stream in (("old",reference),("new",adapted)):
        y,decisions,x=stream.finish()
        repeat=decisions[...,1].bool()
        q=paired(repeat,times,x)
        q.update(motion(m,y,truth))
        metrics.update({name+"_"+k:numpy(v).reshape(-1,4) for k,v in q.items()})
        outputs.append(float(y["residual"].max()))
    flags=torch.stack([a for a,b in adapted.checked],1)
    # Truth-only evaluation of shifted views, never supplied to the policy.
    for k,v in (("altered",changed),("flagged",flags),("correct",flags&changed),("spurious",flags&~changed)):
        metrics[k]=numpy(v.sum((1,2))).reshape(-1,4)
    if not changed.any() and not flags.any():
        assert np.array_equal(metrics["old_any"],metrics["new_any"])
    if not metrics["old_any"].any() and not metrics["new_any"].any():
        assert np.array_equal(metrics["old_position"],metrics["new_position"])
    return metrics,dict(max_residual=max([float(truth["residual"].max()),*outputs]),paths=6)
