def execute(arm,seed,graph):
    if arm=="profile":
        from probe import run
        return run(seed)
    if arm in ("speed","fit"):
        from learn2 import pilot,fit
        return pilot(seed) if arm=="speed" else fit(seed,"a-traincheck")
    if arm=="graph":
        from graph_step import compare
        return compare(seed)
    if arm=="parity":
        from compat import test
        return test(seed)
    if arm in ("dev","demo","confirm","audit"):
        from scoring import execute as score,audit
        return audit(seed) if arm=="audit" else score(seed,dev=arm=="dev",demo=arm=="demo")
    raise ValueError(arm)
