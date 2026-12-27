def execute(arm,seed,graph):
    stage=int(arm[-2:])
    if arm.startswith("calR"):
        from calibrate14 import calibrate
        return calibrate(stage,seed)
    if arm.startswith("reviewR"):
        from rerun14 import practice
        return practice(stage,seed)
    if arm.startswith("sourceR"):
        from replicate14 import generate
        return generate(stage,seed)
    if arm.startswith("scoreR"):
        from rerun14 import run
        return run(stage,seed)
    raise ValueError(arm)
