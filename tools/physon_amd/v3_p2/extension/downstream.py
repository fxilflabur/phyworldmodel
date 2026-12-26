"""Additional P2 jobs; executed with the unmodified P2 lease coordinator."""
import os
from pathlib import Path

E=Path(os.environ["E"])
PRIMARY=Path(os.environ["PRIMARY"])


def execute(arm,seed,graph):
    if arm=="generate":
        import pairs
        return pairs.generate()
    if arm in ("tbench","tiny","newpolicy","rbench"):
        import small
        return small.execute(arm,seed,graph)
    if arm in ("trial","latency"):
        import independent
        return independent.execute(arm,seed)
    raise ValueError(arm)
