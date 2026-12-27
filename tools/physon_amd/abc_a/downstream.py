def execute(arm,seed,graph):
    if arm=="bench":
        from pilot import pilot
        return pilot(seed)
    if arm in ("grid","isolate"):
        from intervene import sweep,isolation
        return (sweep if arm=="grid" else isolation)(seed)
    raise ValueError(arm)
