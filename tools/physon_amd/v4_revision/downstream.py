def execute(arm,seed,graph):
    if arm=="pilotR":
        from choose8r import pilot
        return pilot(seed)
    if arm=="tuneR":
        from choose8r import tune
        return tune(seed)
    if arm=="testR":
        from trial8r import compare
        return compare(seed)
    if arm=="createR":
        from cases8r import generate
        return generate(seed)
    if arm=="mainR":
        from trial8r import score
        return score(seed)
    raise ValueError(arm)
