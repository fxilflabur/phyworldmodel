"""Independent arms share the existing locked dispatcher."""
def execute(arm,seed,graph):
    stage=int(arm[-2:])
    assert stage in (15,16,17)
    if arm.startswith("baseline"):
        from origin17 import baseline
        return baseline(stage,seed)
    if arm.startswith("cache"):
        from prepare17 import create
        return create(stage,seed)
    if arm.startswith("pilot"):
        from train17 import pilot
        return pilot(stage)
    if arm.startswith("fit"):
        from train17 import fit
        return fit(arm,seed)
    if arm=="price17":
        from budget17 import tune
        return tune(seed)
    if arm.startswith("tune"):
        from select17 import evaluate
        return evaluate(stage,seed)
    if arm.startswith("speed"):
        from fork17 import proof
        return proof(stage)
    if arm.startswith("test"):
        from guards17 import guard
        return guard(stage,seed)
    if arm.startswith("new"):
        from lock17 import generate
        return generate(stage,seed)
    if arm.startswith("score"):
        from outcome17 import evaluate
        return evaluate(stage,seed)
    raise ValueError(arm)
