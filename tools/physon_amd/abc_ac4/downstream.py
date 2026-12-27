def execute(arm,seed,graph):
    from trial import LINE,RECORD,read
    if arm=="bench":
        from bank import trial
        return trial(seed)
    if arm.startswith("gen"):
        from bank import generate
        return generate(arm[3:],seed,read(RECORD/(LINE+"-bench")/"bench_101.json")["result"]["batch"])
    if arm=="price":
        from planning import calibration
        return calibration(seed)
    if arm in ("pilot","fit"):
        from stopper import fit
        return fit(seed,arm=="pilot")
    if arm=="cal":
        from evaluate import calibrate
        return calibrate(seed)
    if arm in ("dry","confirm","extra"):
        from scoreboard import run,extra
        return extra(seed) if arm=="extra" else run(seed,arm=="dry")
    raise ValueError(arm)
