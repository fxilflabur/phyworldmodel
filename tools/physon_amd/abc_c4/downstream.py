def execute(arm,seed,graph):
    from trial import LINE,RECORD,read
    if arm=="bench":
        from bank import trial
        return trial(seed)
    if arm.startswith("gen"):
        from bank import generate
        return generate(arm[3:],seed,read(RECORD/(LINE+"-bench")/"bench_101.json")["result"]["batch"])
    if arm in ("speed","atlas"):
        from atlas import benchmark,build
        return benchmark(seed) if arm=="speed" else build(seed)
    if arm in ("pilot","fit"):
        from learning import train
        return train(seed,arm=="pilot")
    if arm in ("cal","confirm","twins"):
        from scoring import calibrate,confirm,twins
        return dict(cal=calibrate,confirm=confirm,twins=twins)[arm](seed)
    raise ValueError(arm)
