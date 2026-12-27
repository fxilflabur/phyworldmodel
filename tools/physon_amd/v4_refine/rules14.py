"""Selection and constraints specified before generating the replication panel. No PyTorch dependency."""
from statistics import mean
import numpy as np

SIZES=(256,64,128)
GROUPS=("main","low","stress")
CONFIG=2026158010
STARTS=(3500000,3510000,3520000)
SEEDS=tuple(range(101,109))
ARMS={11:tuple(f"{c}_{k}" for c in ("X","XB") for k in ("HR","LATCH","force")),
      12:("clear","jpeg","gate","velocity"),13:("multi","fixed","contact","drop","drop_contact"),
      14:("joint","analytic","blend","contact_blend")}
EFFECTS={11:(("X_force","X_LATCH","drag255"),("XB_force","XB_LATCH","drag255")),
         12:(("velocity","jpeg","pos"),("velocity","clear","pos")),
         13:(("contact","multi","j_err"),("drop_contact","drop","j_err")),
         14:(("blend","joint","nll"),("contact_blend","joint","pos"))}
FURTHER={11:tuple((f"{c}_force",f"{c}_LATCH",k) for c in ("X","XB") for k in ("lost255","kin_abs","pos","earlier","later")),
         12:tuple(("velocity",c,k) for c in ("gate","clear") for k in ("pos","vel","early_survivor") if c!="clear" or k!="pos"),
         13:tuple((a,b,k) for a,b in (("contact","multi"),("contact","fixed"),("drop","multi"),
                    ("drop_contact","drop"),("drop_contact","contact")) for k in ("pos","vel","j_err","window")
                    if not(k=="j_err" and b in ("multi","drop") and a in ("contact","drop_contact"))),
         14:tuple((a,b,k) for a,b in (("blend","joint"),("blend","analytic"),("contact_blend","joint"),("contact_blend","blend"))
                  for k in ("nll","pos","joint","material","link") if (a,b,k) not in
                  (("blend","joint","nll"),("contact_blend","joint","pos")))}
REPS=50000
RNG={s:2026159100+s for s in ARMS}


def choose(items):
    score={}
    for s in (11,12,13):
        controls=items[s][-1]
        costs=[]
        for j,recs in enumerate(items[s][:-1]):
            errors=[]
            penalties=0
            for mode in sorted({q["mode"] for q in recs}):
                def pool(group):
                    a=[q for q in group if q["mode"]==mode]
                    assert len(a)==2
                    return {k:mean(q[k] for q in a) for k in a[0] if k not in ("seed","mode")}
                v,b=pool(recs),pool(controls)
                ratio={k:v[k]/b[k] for k in v if b[k]}
                df=v["f1"]-b["f1"]
                if s==11:
                    penalties+=sum((ratio["drag255"]>.95,ratio["lost255"]>1.05,ratio["pos"]>1.02,ratio["kin_abs"]>1.05,df<-.01))
                    errors.append(.60*ratio["drag255"]+.20*ratio["lost255"]+.15*ratio["pos"]+.05*ratio["kin_abs"])
                if s==12:
                    penalties+=sum((ratio["pos"]>1.05,ratio["vel"]>1.05,df<-.01))
                    errors.append(.65*ratio["pos"]+.35*ratio["vel"])
                if s==13:
                    penalties+=sum((ratio["j_err"]>.85,ratio["pos"]>1.03,ratio["vel"]>1.03,df<-.01))
                    errors.append(.40*ratio["j_err"]+.35*ratio["pos"]+.25*ratio["vel"])
            costs.append((int(penalties),mean(errors),j))
        score[s]=costs
    scores=[]
    for j in range(len(items[14][0][0]["loss"])):
        a=[v for q in items[14] for v in q]
        scores.append((0,mean(r["loss"][j]+.2*(1.-r["accuracy"][j]) for r in a),j))
    score[14]=scores
    return {s:min(v)[2] for s,v in score.items()},score
