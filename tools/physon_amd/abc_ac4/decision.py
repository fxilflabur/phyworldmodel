"""A4 x C4: paired tests on actual executions and accounting of observations."""
import numpy as np
from analysis_shared import load,details,records,grid,crossed


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    rows=list(records(path,"j-confirm"))
    assert len(rows)==sum(cfg["panels"].values())*8*len(cfg["models"])
    assert len({(r["arm"],r["seed"],r["split"],r["case"]) for r in rows})==len(rows)
    demo={};audit={};panels={};gates={}
    for r in details(path,"j-confirm"):
        demo.update(r["demo"])
        for k,v in r["audit"].items():
            assert v["exact"] and max(v["delta"].values())<1.e-5 and max(v["physics"])<4.e-6
            z=audit.setdefault(k,dict(orders=0,readings=0,delta=0.,balance=0.))
            z["orders"]+=v["decisions"]
            z["readings"]+=v["measures"]
            z["delta"]=max(z["delta"],max(v["delta"].values()))
            z["balance"]=max(z["balance"],max(v["physics"]))
    paths=np.asarray(cfg["paths"])
    cap=np.asarray(cfg["goals"])[:,2]
    for split,n in cfg["panels"].items():
        assert audit[split]["orders"]==n*8*24
        sel=[r for r in rows if r["split"]==split]
        table={};scores={};orders={};actions={}
        for method in cfg["models"]:
            subset=sorted((r for r in sel if r["arm"]==method),key=lambda r:(int(r["case"]),int(r["seed"])))
            scores[method]=grid(subset,"total",n)
            values={key:float(np.mean([float(r[key]) for r in subset])) for key in subset[0]
                    if key not in ("arm","case","seed","split","order","action")}
            values.update(p95=float(np.quantile(scores[method].mean(1),.95)))
            assert abs(values["total"]-values["best"]-values["regret"])<2.e-6
            assert abs(values["price"]+values["frac"]+values["track"]-values["total"])<2.e-6
            assert abs(values["n0"]+values["n1"]+values["n2"]-1.)<1.e-6
            if method!="random":
                order=orders[method]=np.array([[int(x) for x in r["order"].split(".")] for r in subset])
                act=actions[method]=np.array([[int(x) for x in r["action"].split(".")] for r in subset])
                assert order.shape==act.shape==(n*8,24)
                assert ((order>=0)&(order<37)).all() and ((act>=0)&(act<32)&(act%4<=cap)).all()
                assert abs(values["probes"]-((paths[order]>=0).sum(-1)).mean())<1e-6
                values["frequency"]=(np.bincount(order.ravel(),minlength=37)/order.size).tolist()
            table[method]=values
        assert np.array_equal(paths[orders["roll"],0],paths[orders["paired"],0])
        assert (orders["none"]==0).all() and (orders["two"]>=7).all()
        for key in ("mute","wrong","point","kernel","mean","legacy","same16"):
            assert np.array_equal(orders["roll"],orders[key])
        assert np.array_equal(actions["none"],actions["mute"])
        assert (paths[orders["roll"]]>=0).sum()==audit[split]["readings"]
        floor=table["roll"]["best"]
        def compare(method,corr):
            x=scores["roll"];y=scores[method]
            ci=crossed(x-y,corr,seed=cfg["rng"])
            assert y.mean()>floor
            ci.update(relative=float(x.mean()/y.mean()-1.),control=method,
                      reclaimed=float((y.mean()-x.mean())/(y.mean()-floor)),
                      possible=float(1.-floor/y.mean()))
            return ci
        main=compare(cfg["control"],4)
        null=compare("none",4)
        matched=compare("paired",1)
        extras={k:compare(k,1) for k in ("two","point","mean","same16","one","mute","wrong")} if split in ("test","both") else {}
        panels[split]=dict(table=table,main=main,none=null,paired=matched,extras=extras)
        if split in ("test","both"):
            for name,v in (("strong",main),("none",null)):
                gates[split+"_"+name]=v["reclaimed"]>=.05 and v["lower_seeds"]>=6 and v["corrected_hi"]<0
    reports=list(details(path,"j-checks"))
    assert len(reports)==8
    extra={}
    for split in ("test","both","twins"):
        group=[q["checks"][split] for q in reports]
        assert all(q["identical"] and q["n"]==64*24 for q in group)
        extra[split]={k:float(np.mean([q[k] for q in group])) for k in ("terminal","p95","force","changed")}
        extra[split]["worst"]=float(max(q["high"] for q in group))
    return dict(accepted=all(gates.values()),checks=gates,panels=panels,control=cfg["control"],audit=audit,extra=extra,demo=demo)
