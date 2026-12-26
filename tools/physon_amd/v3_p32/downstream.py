"""P3.2 dispatcher, invoked only by the pinned P2 launcher under a project GPU lease."""
def execute(arm,seed,graph):
    if arm=="generate":
        from teacher32 import generate
        return generate(seed)
    if arm=="cache":
        from samples32 import prepare_job
        return prepare_job(seed)
    if arm in ("audit","invariant"):
        from audit32 import run
        return run(arm,seed)
    if arm.startswith(("bench","fit","smoke")):
        from fit32 import execute as fit
        return fit(arm,seed)
    if arm.startswith(("tune","score","diag","speed","devtest")):
        from run32 import execute as study
        return study(arm,seed)
    raise ValueError(arm)
