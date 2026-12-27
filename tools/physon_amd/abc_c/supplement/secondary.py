"""Frozen paired measure and order sensitivity on independent matched-peak histories."""
from pathlib import Path
import numpy as np
from analysis_shared import records,details,grid,crossed,load

def evaluate(path):
    q=list(records(path,"c-matched"))
    trials=list(details(path,"c-matched"))
    assert len(q)==256*2*42 and len(trials)==4
    assert len({(z["case"],z["seed"],z["arm"],z["law"]) for z in q})==len(q)
    for r in trials:
        assert r["physics"]<=32*np.finfo(np.float32).eps and not r["violations"]
    modes={}
    v={}
    for method in sorted({r["arm"] for r in q}):
        a=[z for z in q if z["arm"]==method]
        eligible=sum(float(z["valid"]) for z in a)
        modes[method]=dict(rank=sum(float(z["correct"]) for z in a)/eligible,
                           changed=float(np.mean([float(z["negative_change"]) for z in a])),
                           shift=float(np.mean([float(z["negative_steps"]) for z in a])))
        if method in ("accum","peak","history"):
            v[method]=grid(a,"correct",256,2)
            if method=="accum":den=grid(a,"valid",256,2)
    diag={k:sum(z["summary"][k] for z in trials) for k in ("eligible","tied","changed512","changed1024","change_fine","negative")}
    assert diag["eligible"]+diag["tied"]==512
    d=crossed(v["accum"]-v["peak"],1,43900077,den)
    extra=crossed(v["accum"]-v["history"],1,43900078,den)
    return dict(methods=modes,primary=d,history=extra,diagnostics=diag,
                passed=diag["eligible"]>=256 and d["delta"]>=.10 and d["lo"]>0 and d["higher_seeds"]>=6)


if __name__=="__main__":
    import json
    print(json.dumps(evaluate(Path("records")),indent=2))
