def execute(arm,seed,graph):
    import experiment as e
    if arm=="bench":return e.bench(seed)
    if arm=="parity":return e.simulate("bench",seed,True)
    if arm=="old":return e.baseline("bench",seed,True)
    if arm.startswith("sim"):return e.simulate(arm[3:],seed)
    if arm.startswith("base"):return e.baseline(arm[4:],seed)
    if arm=="size":
        from compare import pilot
        return pilot(seed)
    if arm in ("pilot","fit"):
        from learning import fit
        return fit(seed,arm=="pilot")
    if arm in ("cal","confirm"):
        from scoring import cal,confirm
        return cal(seed) if arm=="cal" else confirm(seed)
    raise ValueError(arm)
