"""Calibration and invariants only. There is no route here to a confirmation population."""
import torch
from gate32 import R
from world4 import strict


@torch.no_grad()
def dispatch(task,part,index):
    strict()
    assert not (R/"lock.json").exists()
    if task=="grid" and part in ("A","B"):
        from optics20 import grid
        return grid(part,index)
    if task=="select" and part=="A":
        from optics20 import gain
        return gain(index)
    if task=="dev" and part=="A":
        from agreement18 import score
        return score(index)
    if task=="grid" and part=="E":
        from evidencegrid20 import develop
        return develop(task,index)
    if task=="profile" and part=="E":
        from shortlist20 import evaluate
        return evaluate(index)
    if task=="audit" and part in ("A","B"):
        from empty20 import check
        return check(part,index)
    if task=="guard":
        from guards20 import verify
        return verify(part,index)
    if part=="P":
        from testplane20 import develop
        return develop(task,index)
    if part=="V" and task=="select":
        from clockgrid20 import develop
        return develop(task,index)
    if part=="V" and task=="audit":
        from price20 import develop
        return develop(task,index)
    if part=="V" and task=="dev":
        from focusgrid20 import develop
        return develop(task,index)
    if part=="V":
        from testvolume20 import develop
        return develop(task,index)
    if task=="profile":
        from profiles20 import compare
        return compare(part,index)
    raise ValueError((task,part))
