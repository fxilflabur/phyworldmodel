"""FT3 controls, numerical interface checks and sealed independent validation."""
def execute(arm,seed,graph):
    if arm=="pilotMask":
        from controls4 import pilot
        return pilot(seed)
    if arm in ("now","self"):
        from controls4 import control
        return control(arm,seed)
    if arm in ("valnow","valself"):
        from controls4 import calibrate
        return calibrate(arm[3:],seed)
    if arm=="speed":
        from paired4 import speed
        return speed(seed)
    if arm=="new":
        from holdout4 import generate
        return generate(seed)
    if arm=="paired":
        from paired4 import evaluate
        return evaluate(seed)
    raise ValueError(arm)
