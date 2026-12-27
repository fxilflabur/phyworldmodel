"""Freeze selection and all non-test artifacts before the first guard and confirmation."""
import sys
from pathlib import Path
from gate32 import R,S,W,digest,read,persist,success
from parents20 import ancestors,FIELD,LOCK,PACKAGE
from journal20 import CONFIGS,PRIOR_PHASES
from counts20 import DEV,TRAIN,SEEDS
from rank20 import rank,candidates,FAMILIES
from collect20 import receipt


def parameters():
    prior=ancestors(True)
    for phase,n in PRIOR_PHASES.items():
        success(phase,n)
    c={name:read(R/(name+".json")) for name in CONFIGS}
    z=c["finalv"]
    cells=candidates(c)
    assert cells==c["shortlist"]["cells"]
    records=[read(R/f"shortlist/profileE_{k}.json")["result"] for k in range(32)]
    _,choice=rank(records,cells)
    assert choice["policy"]==z["settings"]
    mode,idx,settings=z["settings"]
    p=c["packing"]
    assert p["nominal"] and p["matched"]
    assert c["gatechoice"]["optics"]==digest(R/"optics.json")
    alarm=dict(c["gatechoice"]["settings"],coherent=c["agreement"]["threshold"])
    opt=dict(alarm=alarm,decode=c["optics"]["decode"],prior=c["optics"]["prior"],old=prior,
             plane=c["plane"]["policy"],first_volume=c["volume"]["policy"],volume=(mode,settings),
             residual=c["residual"]["policy"],merge=p["enable"])
    weights={}
    caches={}
    for part in DEV:
        name="ab" if part in ("A","B") else part.lower()
        fn=read(R/f"pilot{name}/pilot{part}_101.json")["result"]
        for seed in SEEDS:
            r=read(R/f"fit{name}/fit{part}_{seed}.json")["result"]
            assert r["seed"]==seed and r["choice"]>0 and r["epochs"]==len(r["curve"])
            assert r["best"]==min(t[1] for t in r["curve"])==r["curve"][r["choice"]-1][1]
            assert r["batch"]==fn["batch"] and r["graph"]==(fn["selected"]=="graph")
            assert r["sha"]==digest(S/"models"/r["name"])
            weights[r["name"]]=r["sha"]
        for j in range(DEV[part]+TRAIN[part]):
            f=receipt(part,j)
            assert f["source"] in ("fit","dev","vdev","volume")
            path=S/"work"/f["name"]
            assert digest(path)==f["sha"]
            caches[f["name"]]=f["sha"]
    assert len(set(weights.values()))==len(weights)==40 and len(caches)==sum(DEV.values())+sum(TRAIN.values())
    persist("strategy",dict(policy=opt,source="fit+dev+cal",parents=[FIELD,LOCK,PACKAGE],
          choices={k:digest(R/(k+".json")) for k in CONFIGS},weights=weights,features=caches,
          code=digest(Path(__file__))))
    print("SELECTION",mode,idx,settings,opt["plane"],alarm,len(caches),digest(R/"strategy.json"),flush=True)


if __name__=="__main__":
    parameters()
