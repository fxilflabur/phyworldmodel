"""Thin entry for the immutable GPU lease provider."""
def execute(arm,seed,graph):
    part=arm[-1]
    code=arm[:-1]
    if code=="base":
        from parents20 import baseline
        return baseline(part,seed)
    if code in ("data","ready"):
        from collect20 import create
        return create(part,seed)
    if code in ("pilot","fit"):
        from learn20 import pilot,fit
        return pilot(part) if code=="pilot" else fit(part,seed)
    if code in ("grid","select","guard","dev","profile","audit"):
        from calibrate20 import dispatch
        return dispatch(code,part,seed)
    if code=="new":
        from seal20 import generate
        return generate(part,seed)
    if code=="score":
        from score20 import evaluate
        return evaluate(part,seed)
    raise ValueError(arm)
