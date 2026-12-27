"""Select only an accelerator that preserves the complete trained rollout, not just a micro-kernel."""
import copy
import sys
import torch
from torch import nn
from trial import BASE,S,RECORD,digest,read,prior,now,SEEDS

import mechanics as M

ACC=BASE.parent/"physon-ft-cuda"
SHA="9c59dc671b437b5a7ee80d9144c7f747ab1a4542b01a0aa295e3bc94a54875db"


def fingerprints():
    return {"archive":SHA,**{p.name:digest(p) for p in sorted((ACC/"engine").glob("*.py"))}}


def accelerate(net):
    import triton
    sys.path.append(str(ACC/"engine"))
    import chunked
    details=read(ACC/"manifest.json")["acceleration"]
    assert details["environment"]==[torch.cuda.get_device_name(),str(torch.__version__),str(torch.version.cuda),str(triton.__version__)]
    proto=copy.deepcopy(net).eval()
    # The adapter changes only the input projection, outside the fused kernels.
    proto.now=nn.Linear(8,32).cuda()
    fast=chunked.chunked(proto,details["configuration"],details["batch64"])
    fast.now=copy.deepcopy(net.now)
    return fast.eval().requires_grad_(False)
