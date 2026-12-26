"""FT2 jobs; model selection uses only the old non-test sources."""
def execute(arm,seed,graph):
    if arm=="pilotW":
        from window_train import pilot
        return pilot(seed)
    if arm in ("adapt","refit"):
        from window_train import train
        return train(arm,seed)
    if arm.startswith("dev"):
        from window_train import evaluate
        return evaluate(arm[3:],seed,graph)
    raise ValueError(arm)
