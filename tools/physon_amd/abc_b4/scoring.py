from analysis_shared import details
from trial import RECORD,lock,inherited
from parent import EXPECTED
from fast import fingerprints
from intervene import PANELS
from decision import AXES

if __name__=="__main__":
    assert inherited()==EXPECTED
    trial,dev=list(details(RECORD,"b-bench"))
    assert trial["verified"] and dev["verified"]
    assert trial["trials"][-1]["rate"]>trial["trials"][-2]["rate"] and trial["accelerator"]==fingerprints()
    print("SEAL",lock({},dict(axes=AXES,panels=PANELS,rng=74148503,bootstrap=50000,accelerator=fingerprints(),
                              mixture=[.5,.25],headroom="d00-d15",criterion="individual attribution")))
