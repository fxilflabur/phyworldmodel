def execute(arm,seed,graph):
    from memory4 import develop,generate,measure
    if arm=="devMem":
        return develop(seed)
    if arm=="prepareMem":
        return generate()
    if arm=="mem":
        return measure(seed)
    raise ValueError(arm)
