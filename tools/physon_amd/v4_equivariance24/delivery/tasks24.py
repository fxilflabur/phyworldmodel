"""Extra experiments use separate source, timing receipts, and held-out conditions."""
def run(item):
    from catalog import case
    if item["op"]=="catalog":
        return case(item["mode"])
    if item["op"]=="visual":
        from showcase import visual
        return visual(item["mode"])
    raise ValueError(item)
