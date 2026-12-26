"""One complete independent training chain per GPU task, under the parent project lock."""
def execute(arm,seed,graph):
    if arm=="chain":
        from chainr import train
        return train(seed)
    if arm=="generateR":
        from panelr import generate
        return generate(seed)
    if arm=="checkR":
        from evaluate_r import benchmark
        return benchmark(seed)
    if arm=="repeat":
        from evaluate_r import score
        return score(seed)
    raise ValueError(arm)
