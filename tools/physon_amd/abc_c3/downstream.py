def execute(arm,seed,graph):
    if arm=="probe":
        from bank import pilot
        return pilot(seed)
    if arm=="larger":
        from bank import larger
        return larger(seed)
    if arm.startswith("gen"):
        from bank import generate
        return generate(arm[3:],seed,32)
    if arm in ("speed","fit"):
        from training import fit
        return fit(seed,arm=="speed")
    if arm in ("pspeed","policy"):
        from policy import fit
        return fit(seed,arm=="pspeed")
    if arm in ("cal","confirm","dry"):
        from scoring import run
        return run(seed,arm=="cal",arm=="dry")
    if arm=="resolution":
        from diagnostics import resolution
        return resolution(seed)
    raise ValueError(arm)
