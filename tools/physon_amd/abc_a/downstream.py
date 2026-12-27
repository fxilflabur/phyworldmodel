def execute(arm,seed,graph):
    if arm=="bench":
        from pilot import pilot
        return pilot(seed)
    if arm in ("grid","isolate"):
        from intervene import sweep,isolation
        return (sweep if arm=="grid" else isolation)(seed)
    if arm in ("fit","speed"):
        from adapt import fit,speed
        return (fit if arm=="fit" else speed)(seed)
    if arm=="fast":
        from variant import test
        return test(seed)
    raise ValueError(arm)
