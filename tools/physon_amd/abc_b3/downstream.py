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
    raise ValueError(arm)
