"""Read only a registered model file for the selected seed and verify its hash before loading."""
import torch
from common import ROOT,read,sha


def trained(track,seed,hashes=None,device="cuda"):
    if track=="events":
        from events21 import EventStream as Model
    elif track=="repeat":
        from stream21 import Repeat as Model
    elif track=="breaks":
        from timing23 import TimeHead as Model
    else:
        raise ValueError(track)
    path=ROOT/"private"/"weights"/f"{track}_{seed}.pt"
    h=hashes[path.name] if hashes is not None else read(ROOT/"records"/f"train_{track}"/f"fit_{seed}.json")["sha"]
    if sha(path)!=h:
        raise ValueError("Wrong weights")
    model=Model()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return model.to(device).eval().requires_grad_(False)
