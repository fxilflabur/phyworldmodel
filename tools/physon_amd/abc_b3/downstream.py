def execute(arm,seed,graph):
    if arm=="probe":
        from base3 import bench
        return bench(seed)
    raise ValueError(arm)
