"""Lease worker entry points for the isolated P3.0 / P3.1 run."""
import os
from pathlib import Path
PRIMARY=Path(os.environ["P2"])
E=Path(os.environ["Q"])/"extension"


def execute(arm,seed,graph):
    from common import W,read_json
    if arm=="wiring":
        from checks31 import wiring
        return wiring()
    assert read_json(W/"records/interfaces-r1/wiring_42.json")["result"]["status"]=="PASS"
    if arm.startswith("bench") or arm.startswith("pilot") or arm.startswith("fit"):
        import fit31
        return fit31.execute(arm,seed)
    if arm=="generate":
        import panel31
        return panel31.generate()
    if arm.startswith("inference") or arm.startswith("score") or arm=="cost":
        import eval31
        return eval31.execute(arm,seed)
    raise ValueError(arm)
