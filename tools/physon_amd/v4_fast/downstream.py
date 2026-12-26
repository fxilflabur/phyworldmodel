"""Post-score implementation checks. The original panel is never opened here."""
def execute(arm,seed,graph):
    if arm=="traceFT":
        from profile4 import profile
        return profile(seed)
    if arm.startswith("probe"):
        from compare_fast import probe
        return probe(arm,seed)
    if arm=="pairSpeed":
        from compare_fast import verify
        return verify(seed)
    if arm=="independent":
        from validate_fast import independent
        return independent(seed)
    raise ValueError(arm)
