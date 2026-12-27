def execute(arm,seed,graph):
    if arm=="dryD":
        from trial7d import pilot
        return pilot(seed)
    if arm=="newD":
        from cases7d import generate
        return generate(seed)
    if arm=="scoreD":
        from trial7d import evaluate
        return evaluate(seed)
    raise ValueError(arm)
