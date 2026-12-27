"""One mixed, longest-first queue, independent modules and distinct job identities."""
def execute(arm,seed,graph):
    if arm in ("warmData","baseData","paper"):
        from paper import generate
        return generate(arm,seed)
    if arm in ("probe8","probe9","probe10"):
        if arm=="probe8":
            from confidence8 import pilot
        elif arm=="probe9":
            from optical9 import pilot
        else:
            from solid10 import pilot
        return pilot(seed)
    if arm in ("tune8","fit9","fit10"):
        if arm=="tune8":
            from confidence8 import calibrate as train
        elif arm=="fit9":
            from learn9 import train
        else:
            from train10 import train
        return train(seed)
    if arm in ("qual8","qual9","qual10"):
        from guards import evaluate
        return evaluate(arm,seed)
    if arm in ("score8","score9","score10","scene10"):
        if arm=="scene10":
            from volume_data import scenes as run
        elif arm=="score10":
            from evaluate10 import run
        else:
            from evaluate2 import launch
            return launch(arm,seed)
        return run(seed)
    if arm in ("render8","render9","render10"):
        from examples import build
        return build(arm,seed)
    raise ValueError(arm)
