def execute(arm,seed,graph):
    if arm=="bench":
        from validate import benchmark
        return benchmark(seed)
    if arm=="probe" or arm.startswith("make"):
        from prepare import trial,create
        return trial(seed) if arm=="probe" else create(arm[4:],seed)
    if arm in ("speed","fit"):
        from learn import train
        return train(seed,arm=="speed")
    raise ValueError(arm)
