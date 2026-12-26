"""GPU jobs after a seed's training cohort and initial hidden states are fixed."""
def execute(arm,seed,graph):
    if arm=="fbench":
        import fine
        return fine.bench(seed)
    if arm in ("FL","FC"):
        import fine
        return fine.train(arm,seed,arm in graph.split("+"))
    if arm in ("motion","mbench"):
        import motion
        return motion.execute(arm,seed,graph)
    if arm in ("policy","pbench"):
        import policy
        return policy.execute(arm,seed,graph)
    if arm in ("evaluate","measure","replay"):
        import evaluation
        return evaluation.execute(arm,seed,graph)
    raise ValueError(arm)
