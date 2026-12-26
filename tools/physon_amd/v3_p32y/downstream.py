"""P3.2Y jobs under the project lease provider."""
def execute(arm,seed,graph):
    if arm=="twins":
        from twins import execute_twins
        return execute_twins(seed)
    if arm=="pilot":
        from runy import pilot
        return pilot(seed)
    if arm=="simulate":
        from panel import generate
        return generate(seed)
    if arm.startswith("compare"):
        from runy import compare
        return compare(arm[-1],seed)
    if arm=="belief":
        from runy import estimate
        return estimate(seed)
    raise ValueError(arm)
