def execute(arm,seed,graph):
    if arm=="bench":
        from pilot import pilot
        return pilot(seed)
    if arm in ("diag","confirm"):
        from diagnose import experiment
        return experiment(seed,arm)
    if arm=="cal":
        from candidate import screen
        return screen(seed)
    raise ValueError(arm)
