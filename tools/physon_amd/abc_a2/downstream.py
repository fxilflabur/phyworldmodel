def execute(arm,seed,graph):
    if arm=="profile":
        from probe import run
        return run(seed)
    raise ValueError(arm)
