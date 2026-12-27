def execute(arm,seed,graph):
    if arm=="bench":
        from validate import benchmark
        return benchmark(seed)
    if arm=="slate":
        from branches import benchmark
        return benchmark(seed)
    raise ValueError(arm)
