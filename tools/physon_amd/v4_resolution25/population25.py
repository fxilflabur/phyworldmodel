"""Acquisition and teacher generator. Prediction code does not import this module."""
import torch

from common import SEEDS, SHAPES, estimate, solid
from scenes import population, image_seed, CODES, PANELS, oracle
from grid19 import probe
from probe16 import expose, PULSE
from refine22 import SplitMesh, refine

SPACE = 2026122925
SPLITS = ("bench", "pilot", "fit", "dev", "cal", "show", "test", "repeat", "stress", "qa")


def identity(split, panel):
    return [SPACE, SPLITS.index(split), 25, PANELS.index(panel)]


@torch.no_grad()
def observe(app, split, panel, start, families):
    key = identity(split, panel)
    m, rig, _ = app.primary.domain(SHAPES[CODES.get(panel, 0)])
    g = SplitMesh(m)
    p, d = population(m, key, start, families)
    acq, res = probe(m, p, truth=d)
    if float(res.max()) > 2.e-5:
        raise RuntimeError("invalid probe")
    images = [expose(rig, acq[:, j].contiguous(), t, image_seed(key, start, 100+j), panel=="joint")
              for j, t in enumerate(PULSE)]
    return m, g, p, d, rig, images


def from_start(g, p, belief, net):
    w = g.old.world(p, net, belief["material"], belief["absent"])
    w, _ = refine(g, w)
    w.advance(80)
    if w.fault.any() or float(w.res.max()) > 2.e-5:
        raise RuntimeError("invalid prefix")
    return w
