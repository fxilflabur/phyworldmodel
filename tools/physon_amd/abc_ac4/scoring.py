"""Freeze only after both serial and batched decision paths agree on development and calibration."""
from trial import lock,RECORD,SEEDS,digest
from evaluate import files,setup,ARMS,CONTROLS,PANELS
from analysis_shared import details
from planning import shared,hashes
from mission import GOALS
from grip import PATHS,COMMANDS

if __name__=="__main__":
    for phase in ("bench","prepare","price2","learn","fit","cal","dry"):
        items=list(details(RECORD,"j-"+phase))
        if phase=="dry":
            assert len(items)==2
            assert all(c["exact"] for res in items for c in res["audit"].values())
    models=shared()
    cfg=setup()
    assert all(q[cfg["control"]]>q["floor"] for q in cfg["calibration"].values())
    cfg.update(atlas=hashes(),models=ARMS,comparators=CONTROLS,bootstrap=50000,rng=80142716,
               panels=PANELS,goals=GOALS,paths=PATHS,commands=COMMANDS,receipt=digest(RECORD/"receipt.json"))
    print("BASE",cfg["calibration"],cfg["control"],cfg["margin"])
    print("SEAL",lock(files(),cfg))
