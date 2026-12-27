def execute(arm,seed,graph):
    if arm=="profile":
        from probe import run
        return run(seed)
    if arm in ("speed","fit"):
        from learn2 import pilot,fit
        return pilot(seed) if arm=="speed" else fit(seed,"b-traincheck")
    if arm=="graph":
        from graph_step import compare
        return compare(seed)
    if arm=="parity":
        from compat import test
        return test(seed)
    if arm in ("dev","confirm"):
        from scoring import run
        return run(seed,dev=arm=="dev")
    if arm in ("confirm","dev"):
        from scoring import run
        return run(seed,dev=arm=="dev")
    raise ValueError(arm)
