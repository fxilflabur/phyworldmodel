def execute(arm,seed,graph):
    if arm=="pilotMask":
        from train_sensor import pilot
        return pilot(seed)
    if arm=="learnMask":
        from train_sensor import train
        return train(seed)
    if arm=="newMask":
        from source_sensor import generate
        return generate(seed)
    if arm=="scoreMask":
        from test_sensor_panel import score
        return score(seed)
    raise ValueError(arm)
