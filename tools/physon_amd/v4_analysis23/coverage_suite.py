"""Run short, independent material jobs under a single project lease before further scoring."""
from suite23 import dispatch,program,digest,receipt,base
import sys
COVERAGE="98b7023fb3f0a8ea4a0ce65896fcff0f73bf226beca4ad3a6736513ca5cfbe3c"


if __name__=="__main__":
    if sys.argv[1]=="train":
        ok=dispatch(COVERAGE,["c_pilot coverage_c.py pilot","c_bench materials_c.py bench",
             "c_fit materials_c.py fit","c_check coverage_c.py check"])
    elif sys.argv[1]=="score":
        ok=dispatch(COVERAGE,["c_score coverage_c.py score "+sys.argv[2]])
    else:
        raise SystemExit("Use train/score")
    sys.exit(0 if ok else 1)
