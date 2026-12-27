"""All four directions use the same longest-job-first queue and physical GPU leases."""
def execute(arm,seed,graph):
    stage=int(arm[-2:])
    assert stage in (11,12,13,14)
    if arm.startswith("baseline"):
        from base14 import baseline
        return baseline(stage)
    if arm.startswith("cache"):
        from cache14 import build
        return build(stage,seed)
    if arm.startswith("pilot"):
        from fit14 import pilot
        return pilot(stage)
    if arm.startswith("fit"):
        from fit14 import train
        return train(stage,seed)
    if arm.startswith("tune"):
        from audit14 import tune
        return tune(stage,seed)
    if arm.startswith("guard"):
        from audit14 import guard
        return guard(stage,seed)
    if arm=="challenge11":
        from tune11 import check
        return check(seed)
    if arm.startswith("practice"):
        from measure14 import practice
        return practice(stage,seed)
    if arm.startswith("source"):
        from confirm14 import source
        return source(stage,seed)
    if arm.startswith("score"):
        from measure14 import score
        return score(stage,seed)
    raise ValueError(arm)
