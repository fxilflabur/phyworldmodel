"""Entry points called by the pinned per-UUID lease runner."""
def execute(arm,seed,graph):
    if arm=="pilot7":
        from pilot7 import pilot
        return pilot(seed)
    if arm.startswith("gain"):
        from calibrate7 import gains
        return gains(arm[4:],seed)
    if arm=="profile7":
        from learn7 import profile
        return profile(seed)
    if arm.startswith("train"):
        from learn7 import fit
        return fit(arm[5:],seed)
    if arm.startswith("tune"):
        from calibrate7 import tune
        return tune(arm[4:],seed)
    if arm=="guard7":
        from audit7 import audit
        return audit(seed)
    if arm=="new7":
        from panel7 import generate
        return generate(seed)
    if arm=="score7":
        from score7 import evaluate
        return evaluate(seed)
    if arm=="demo7":
        from demo7 import demo
        return demo(seed)
    raise ValueError(arm)
