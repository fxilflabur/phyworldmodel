def execute(arm,seed,graph):
    if arm=="bench":
        from validate import benchmark
        return benchmark(seed)
    if arm in ("slate","precision"):
        from branches import benchmark
        return benchmark(seed)
    if arm.startswith("sim"):
        from scene import simulate
        return simulate(arm[3:],seed,arm=="simsweep")
    if arm=="bridge":
        from handoff import reopen
        return reopen(seed)
    if arm=="cal":
        from choice import calibrate
        return calibrate(seed)
    if arm in ("dry","confirm"):
        from measures import run
        return run(seed,arm=="dry")
    if arm=="stress":
        from inspect5 import exercise
        return exercise(seed)
    raise ValueError(arm)
