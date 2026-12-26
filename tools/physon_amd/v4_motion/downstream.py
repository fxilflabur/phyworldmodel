def execute(arm,seed,graph):
    if arm=="pilotAll":
        from train_motion import pilot
        return pilot(seed)
    if arm in ("fitAll","freeFill","freeAll"):
        from adapt_motion import train
        return train(seed,arm)
    if arm=="newMotion":
        from source_motion import generate
        return generate(seed)
    if arm=="scoreMotion":
        from score_motion import score
        return score(seed)
    raise ValueError(arm)
