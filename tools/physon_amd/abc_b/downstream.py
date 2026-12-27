def execute(arm,seed,graph):
    if arm=="bench":
        from pilot import pilot
        return pilot(seed)
    raise ValueError(arm)
