"""Only parent training and calibration data are readable from the development loader."""
from pathlib import Path
import os
import torch
import core32 as C
from datax import S32,restored,parent,join,FIELDS
from spatial import Spatial,attach
from heads32 import Hazard

PZ=Path(os.environ.get("PZ","/nonexistent"))
SZ=Path(os.environ.get("SZ","/nonexistent"))
SEAL="821e757f2191e3445f4cffbe3c3d79bb5f4636f87e41f4849e1b897e356a675a"


def inherited():
    p=PZ/"records/seal.json"
    assert C.digest(p)==SEAL
    lock=C.read_json(p)
    for f,h in lock["programs"].items():
        assert C.digest(PZ/f)==h
    px=Path(os.environ["PX"])
    assert C.digest(px/"records/xplan.json")=="605e836be3eceadf547068016faade418c9d70ab92bf4f47d015bef0e314d26e"
    for f,h in C.read_json(px/"records/xplan.json")["programs"].items():
        assert C.digest(px/f)==h
    return lock


def build(seed):
    assert seed in range(42,47)
    m=attach(C.Mesh())
    parent_lock=inherited()
    base,cfg=restored("D",seed)
    def weights(arm):
        f=SZ/f"models/{arm}_{seed}.pt"
        assert C.digest(f)==parent_lock["weights"][f.name]
        return C.pack(f)
    ref=Spatial("A3")
    ref.load_state_dict(weights("D")["A3"])
    other=Hazard()
    other.load_state_dict(weights("F")["F0"])
    nets=(*base[:3],ref.requires_grad_(False).eval().cuda())
    alt=(*base[:2],other.requires_grad_(False).eval().cuda(),nets[-1])
    return m,nets,alt,cfg["settings"],cfg["release"]["write"]["beta"]


def data(split,batch=0):
    assert split in ("fit","dev","cal")
    assert 0<=batch<(8 if split=="fit" else 1)
    lock=parent()["train_data"]
    files=[S32/f"data/{split}_{i:04d}.pt" for i in range(64*batch,64*batch+64,16)]
    for f in files:
        assert C.digest(f)==lock[f.name]
    return join(files,FIELDS)
