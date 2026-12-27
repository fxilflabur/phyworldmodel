def execute(arm,seed,graph):
    import intervene as b
    if arm=="bench":return b.benchmark(seed)
    if arm=="pilot":return b.panel(seed,"dev",0,(76,128),True)
    if arm=="confirm":return b.run(seed)
    raise ValueError(arm)
