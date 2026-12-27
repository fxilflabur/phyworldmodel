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
    if arm in ("cal","confirm","sample"):
        from scoring import calibrate,confirm,sample
        return {"cal":calibrate,"confirm":confirm,"sample":sample}[arm](seed)
    raise ValueError(arm)
