"""Disjoint confirmation using the unchanged worker and GPU lease contract."""
def execute(arm,seed,graph):
    stage=arm[-1]
    task=arm[:-1]
    if task=="data":
        from generate_r20 import cache
        return cache(stage,seed)
    if task in ("pilot","fit"):
        from train_y20 import pilot,fit
        return pilot(stage) if task=="pilot" else fit(stage,seed)
    if task in ("probe","grid","check","tune","compare","matched","extra"):
        from tune_y20 import dispatch
        return dispatch(stage,task,seed)
    if task=="new":
        from confirm_y20 import generate
        return generate(stage,seed)
    if task=="score":
        from execute_y20 import evaluate
        return evaluate(stage,seed)
    raise ValueError(arm)
