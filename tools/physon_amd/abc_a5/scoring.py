from choice import calibration,networks,JOINT,PANELS,BASE,MORE,KEY
from branches import KEYS,ACTIONS
from goals import GOALS
from trial import LINE,RECORD,digest,read,lock,inherited,TRANSFER_LOCK
from analysis_shared import details


def freeze():
    for phase in ("bench","slate","stable","prepare","cal","dry2","stress"):
        checks=list(details(RECORD,LINE+"-"+phase))
        assert checks
        if phase=="stable":
            assert checks[-1]["proof"]["exact"]
            assert max(max(t["delta"].values()) for t in checks[-1]["trials"])<1.e-5
    cfg=calibration()
    if JOINT:
        from handoff import check
        sources={k:check(k) for k in ("a","c")}
        expected={k:h for r in sources.values() for k,h in r["weights"].items()}
        assert expected==inherited() and len(expected)==16
        cfg.update(links={k:digest(RECORD/(k+"-receipt.json")) for k in sources})
        assert list(details(RECORD,"j-bridge"))[0]["exact"]
        files={}
        cfg.update(controls=["roll","explicit"],models=BASE+MORE)
    else:
        assert read(RECORD/"release.json")["calibration"]==cfg
        files=networks()
        assert read(RECORD/"release.json")["weights"]==files and len(files)==8
        cfg.update(controls=["direct","open"],models=BASE,receipt=digest(RECORD/"release.json"))
    cfg.update(bootstrap=50000,rng=100240231 if JOINT else 91240801,panels=PANELS,
               selected=KEY,keys=KEYS,actions=ACTIONS,goals=GOALS,mainline=TRANSFER_LOCK)
    print("locked",cfg["controls"],cfg["selected"],cfg["mix"],cfg["feedback"],cfg["robust"])
    print("SEAL",lock(files,cfg))


if __name__=="__main__":freeze()
