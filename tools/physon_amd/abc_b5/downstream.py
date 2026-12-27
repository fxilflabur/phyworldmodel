def execute(arm,seed,graph):
    if arm=="bench":
        from frozen import benchmark
        return benchmark(seed)
    raise ValueError(arm)
