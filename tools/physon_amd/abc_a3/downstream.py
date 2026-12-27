def execute(arm,seed,graph):
    if arm=="probe":
        from base3 import bench
        return bench(seed)
    if arm.startswith("make"):
        from planner import collect
        return collect(arm[4:],seed,arm=="makebench")
    if arm in ("speed","fit"):
        from rank import train
        return train(seed,arm=="speed")
    if arm in ("cal","confirm"):
        from scoring import run
        return run(seed,arm=="cal")
    raise ValueError(arm)
