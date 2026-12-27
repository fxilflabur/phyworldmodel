"""Use development and calibration inputs only."""
from gate32 import R
import torch
from import20 import strict


@torch.no_grad()
def dispatch(part,task,index):
    strict()
    assert not (R/"lock.json").exists()
    if task=="extra":
        from additional20 import evaluate
        return evaluate(index)
    if task=="matched":
        from couplegrid20 import evaluate
        return evaluate(index)
    if task=="check":
        from check_y20 import guard
        return guard(part,index)
    if part=="P":
        from compare_y20 import evaluate
        return evaluate(task,index)
    from select_y20 import collect
    return collect(part,task,index)
