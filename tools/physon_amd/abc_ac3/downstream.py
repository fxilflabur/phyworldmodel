def execute(arm,seed,graph):
    if arm=="probe":
        from bank import pilot
        return pilot(seed)
    if arm.startswith("gen"):
        from bank import generate
        return generate(arm[3:],seed,8)
    raise ValueError(arm)
