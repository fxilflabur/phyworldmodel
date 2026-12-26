"""P3.3A jobs routed by the existing GPU lease scheduler."""
def execute(arm,seed,graph):
    if arm=="benchZ":
        from trainz import profile
        return profile(seed)
    if arm.startswith("train"):
        from trainz import train
        return train(arm[5:],seed)
    if arm=="verifyZ":
        from predictz import integrity
        return integrity(seed)
    if arm=="source":
        from panelz import generate
        return generate(seed)
    if arm.startswith("roll"):
        from predictz import evaluate
        return evaluate(arm[4:],seed)
    raise ValueError(arm)
