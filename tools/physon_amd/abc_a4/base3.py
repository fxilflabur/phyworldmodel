"""Read-only loading of released parent networks and end-to-end batch parity."""
import copy
import torch
from torch import nn
from trial import prior, W, RECORD, S, digest, read, inherited, profile, now, LINE
from fast import accelerate, fingerprints
import mechanics as M
from parent import EXPECTED

ACTION=LINE=="a"
if ACTION:import commands


def old(base,seed):
    assert inherited()==EXPECTED
    net=copy.deepcopy(base)
    if ACTION:net.now=nn.Linear(17,32,device="cuda")
    path=W.parents[1]/"inherited"/f"joint_{seed}.pt"
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["state"])
    return net.eval().requires_grad_(False)
