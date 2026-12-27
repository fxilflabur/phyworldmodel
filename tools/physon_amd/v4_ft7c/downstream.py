def execute(arm,seed,graph):
    if arm=="profileC":
        from learn7c import profile
        return profile(seed)
    if arm=="fitC":
        from learn7c import fit
        return fit(seed)
    if arm=="trialC":
        from closed7c import validate
        return validate(seed)
    if arm=="newC":
        from cases7c import generate
        return generate(seed)
    if arm=="scoreC":
        from closed7c import score
        return score(seed)
    raise ValueError(arm)
