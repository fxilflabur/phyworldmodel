def execute(arm,seed,graph):
    if arm=="bench":
        from frozen import benchmark
        return benchmark(seed)
    if arm in ("pilot","fit"):
        from hazard import train
        return train(seed,arm=="pilot")
    if arm in ("cal","confirm"):
        from scoring import run
        return run(seed,arm=="cal")
    raise ValueError(arm)
