"""Predeclared source x seed endpoint comparisons. No neural dependencies."""
import numpy as np
from analysis_shared import load,records,details,grid,crossed


def evaluate(path):
    lock=load(path/"lock.json")
    line=lock["stage"]
    joint=line=="j"
    cfg=lock["settings"]
    key=cfg["primary"];control=cfg["control"]
    rows=list(records(path,line+"-confirm"))
    assert len(rows)==sum(cfg["panels"].values())*8*len(cfg["methods"])
    assert len({(r["split"],r["seed"],r["arm"],r["case"]) for r in rows})==len(rows)
    endpoints={};checks={};online={};examples={}
    group=24 if joint else 1
    for result in details(path,line+"-confirm"):
        for panel,item in result["audit"].items():
            acc=online.setdefault(panel,dict(decisions=0,delta=0.,violations=0.))
            acc["decisions"]+=item["count"]
            acc["delta"]=max(acc["delta"],max(item["maximum"].values()))
            acc["violations"]=max(acc["violations"],max(item["invariants"]))
            assert item["exact_decisions"]
            if panel in result:examples[panel]=result[panel]
    for split,n in cfg["panels"].items():
        q=[r for r in rows if r["split"]==split]
        table={};values={}
        for method in cfg["methods"]:
            cells=[r for r in q if r["arm"]==method]
            scores=grid(cells,key,n)
            values[method]=scores
            result={k:float(np.mean([float(r[k]) for r in cells])) for k in cells[0]
                    if k not in ("seed","case","split","order","commands","arm","action")}
            result.update(p95=float(np.quantile(scores.mean(1),.95)),worst=float(scores.mean(1).max()))
            if method!="random":
                loc=np.array([[int(a) for a in r["order"].split(".")] for r in cells])
                assert loc.shape==(n*8,group)
                if method=="none":assert (loc==0).all()
                elif method=="one":assert ((loc>0)&(loc<7)).all()
                else:assert ((loc>=7)&(loc<37)).all()
                hist=np.bincount(loc.ravel(),minlength=37)
                result["frequency"]=(hist/hist.sum()).tolist()
                if joint:
                    act=np.array([[int(a) for a in r["commands"].split(".")] for r in cells])
                    assert act.shape==loc.shape
                    assert ((act>=0)&(act<16)&((act%4)<=np.array(cfg["goals"])[:,2])).all()
            table[method]=result
        assert online[split]["decisions"]==n*8*group
        assert online[split]["delta"]<1.e-5 and online[split]["violations"]<4.e-6
        def contrast(method,corr):
            a,b=values["active"],values[method]
            info=crossed(a-b,corr,seed=cfg["rng"])
            info.update(control=method,change=float(a.mean()/b.mean()-1.))
            return info
        corr=4 if joint else 2
        main=contrast(control,corr)
        null=contrast("none",4 if joint else 1)
        feedback=contrast("pre",1)
        endpoints[split]=dict(table=table,main=main,none=null,feedback=feedback)
        if split in ("test","both"):
            for what,info in ([("main",main),("none",null)] if joint else [("main",main)]):
                checks[split+"_"+what+"_effect"]=info["change"]<=-.05
                checks[split+"_"+what+"_confidence"]=info["corrected_hi"]<0
                checks[split+"_"+what+"_seeds"]=info["lower_seeds"]>=6
    checks["safe"]=all(float(r["broken"])==0 for r in rows)
    extra=list(details(path,line+"-checks"))
    resolution=[r for r in extra if "panels" in r]
    assert len(resolution)==8
    diagnostic={}
    for panel in ("test","both"):
        rep=[r["panels"][panel] for r in resolution]
        diagnostic[panel]={k:np.mean([r[k] for r in rep],axis=0).tolist() for k in rep[0] if k!="worst"}
        diagnostic[panel]["worst"]=np.max([r["worst"] for r in rep],axis=0).tolist()
    if joint:
        twins=next(r for r in extra if "pairs" in r)
        assert twins["identical_input"] and twins["identical_action"] and twins["pairs"]==64
        diagnostic["twins"]=twins
    return dict(accepted=all(checks.values()),checks=checks,control=control,primary=key,panels=endpoints,
                checks_online=online,diagnostic=diagnostic,examples=examples)
