def execute(arm,seed,graph):
    if arm=="probeB":
        from trial7 import pilot
        return pilot(seed)
    if arm=="newB":
        from separate7 import generate
        return generate(seed)
    if arm=="checkB":
        from trial7 import run
        return run(seed)
    raise ValueError(arm)
