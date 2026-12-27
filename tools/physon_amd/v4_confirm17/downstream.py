"""Retain the audited lease and process launcher, vary only the task dispatch."""
def execute(arm,seed,graph):
    if arm=="joint":
        from shared17 import create
        return create(seed)
    stage=int(arm[-2:])
    if arm.startswith("pilot"):
        from trainr17 import pilot
        return pilot(stage)
    if arm.startswith("fit"):
        from trainr17 import fit
        return fit(arm,seed)
    if arm.startswith("tune"):
        from preflight17 import calibrate
        return calibrate(seed)
    if arm.startswith("test"):
        from preflight17 import guard
        return guard(stage,seed)
    if arm.startswith("new"):
        from lockr17 import generate
        return generate(stage,seed)
    if arm.startswith("score"):
        from predict17 import evaluate
        return evaluate(stage,seed)
    raise ValueError(arm)
