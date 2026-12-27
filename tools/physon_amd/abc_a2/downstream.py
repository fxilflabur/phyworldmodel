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
    raise ValueError(arm)
