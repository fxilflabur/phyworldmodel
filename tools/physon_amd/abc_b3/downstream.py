def execute(arm,seed,graph):
    if arm=="probe":
        from base3 import bench
        return bench(seed)
    if arm=="speed":
        from learn import pilot
        return pilot(seed)
    if arm=="graph":
        from graph_step import compare
        return compare(seed)
    if arm=="fit":
        from learn import fit
        return fit(seed)
    if arm in ("cal","confirm"):
        from scoring import run
        return run(seed,arm=="cal")
    raise ValueError(arm)
