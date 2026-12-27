"""Score the measurement adapter separately from autonomous motion."""
import numpy as np
import torch
from camera9 import SEQ,MODES
from optical9 import simulate,tracker
from raster9 import captured
from observer7 import prior_view
from pilot7 import elapsed
from metrics7 import COLS,score

VISION=("S","V","D","VD","A","VD8")
IMAGING=("accepted","available","correct","false","local_sum","local_sq","image_center_mae")
SENSOR_SEEDS={"fit":2026129211,"dev":2026129212,"cal":2026129213,"main":2026129214,"low":2026129215,"stress":2026129216,"demo":2026129217}


def render(d,group,start):
    seed=1000*SENSOR_SEEDS[group]+start
    return captured(d["x"],seed,group=="stress")


def readings(d,y,visible,method):
    records=[]
    for j,(p,log) in enumerate(zip(y["measurements"],y["logs"]),1):
        if method in ("S","V"):
            valid=visible[:,j,:,0]
        elif method=="D":
            valid=visible[:,j,:,1]
        else:
            valid=visible[:,j].any(-1)
        success=valid&p.seen
        delta=(p.xy-d["x"][:,p.frame]).norm(dim=-1)
        # The search window is from pre-update model positions, never true centroids.
        pre=(log[2]-d["x"][:,p.frame]).norm(dim=-1)
        row=[p.seen.sum(1),valid.sum(1),success.sum(1),(p.seen&~valid).sum(1),
             (delta*success).sum(1),(delta.square()*success).sum(1),(pre*success).sum(1)]
        assert not p.known.any() and not p.broken.any()
        records.append(torch.stack(row,-1).double())
    assert len(records)==4
    return torch.stack(records,1).cpu().numpy()


def summarize(frame):
    sums=frame.reshape(-1,len(IMAGING)).sum(0)
    accepted,visible,correct,wrong,total,square,center=sums
    return dict(coverage=float(accepted/(frame.shape[0]*4*1600)),recall=float(correct/max(visible,1)),
                precision=float(correct/max(accepted,1)),local_mae=float(total/max(correct,1)),
                rmse=float((square/max(correct,1))**.5),before=float(center/max(correct,1)),
                false=float(wrong/(frame.shape[0]*4)))
