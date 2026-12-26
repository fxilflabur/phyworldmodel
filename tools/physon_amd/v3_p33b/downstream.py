"""Lease-aware B64 routing study."""
def execute(arm,seed,graph):
    if arm=="baseB":
        from trainb import pilot
        return pilot(seed)
    if arm=="learn":
        from trainb import train
        return train(seed)
    if arm=="caps":
        from trainb import calibrate
        return calibrate(seed)
    if arm=="verifyB":
        from trainb import verify
        return verify(seed)
    if arm=="newB":
        from panelb import generate
        return generate(seed)
    if arm=="finalB":
        from confirmb import evaluate
        return evaluate(seed)
    raise ValueError(arm)
