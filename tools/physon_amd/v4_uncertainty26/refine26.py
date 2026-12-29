"""Re-evaluate the same measurements at one newly propagated physical hypothesis."""
from common import solid
from memory22 import sequential
from writeback import inputs
from features26 import diagnostics
from transformer26 import corrected


def reevaluate(app,shown,bundle,first):
    g,cam,q,frames=shown[4:]
    z=corrected(first,shown[0],diagnostics(app,shown,bundle))
    z["absent"]=z["prob"]>=.45
    w=sequential(g,q,z,solid(app))
    data=inputs(g,cam,q,z,w,frames)
    return z,w,data,bundle[3]
