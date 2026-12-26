"""v0.4 jobs under the existing exclusive GPU lease."""
def execute(arm,seed,graph):
    if arm=="packFT":
        from features4 import cache
        return cache(seed)
    if arm=="profileFT":
        from train4 import profile
        return profile(seed)
    if arm.startswith("train"):
        from train4 import train
        return train(arm[5:],seed,graph)
    if arm.startswith("validate"):
        from dev4 import assess
        return assess(arm[8:],seed,graph)
    if arm=="checkFT":
        from dev4 import check
        return check(seed)
    if arm=="generateFT":
        from panel4 import generate
        return generate(seed)
    if arm.startswith("eval"):
        from confirm4 import evaluate
        return evaluate(arm[4:],seed,graph)
    raise ValueError(arm)
