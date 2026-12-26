"""Entry point for GPU leases. The intervention jobs only see new diagnostic cases."""
def execute(arm,seed,graph):
    if arm=="new":
        from datax import parent,make
        parent()
        return make(seed)
    if arm=="baseline":
        from inspectx import benchmark
        return benchmark(seed)
    if arm.startswith("calibrate"):
        from inspectx import calibrate
        return calibrate(arm[-1],seed)
    if arm.startswith("investigate"):
        from inspectx import diagnose
        return diagnose(arm[-1],seed)
    raise ValueError(arm)
