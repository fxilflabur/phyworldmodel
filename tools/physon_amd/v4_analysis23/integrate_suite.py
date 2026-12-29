"""Transfer tests use a verified driver and the original project-wide lease."""
from suite23 import dispatch,digest,base
import sys
BRIDGE="6a34fbaaa5ff77f4d40abf2a9c9acb664095f9b1d06637e7a892f39e1db327ef"


if __name__=="__main__":
    if sys.argv[1]!="score":
        raise SystemExit("Expected score and digest")
    arms=[dispatch(BRIDGE,["b_visual bridge.py demonstrate"]),
          dispatch(BRIDGE,["b_pilot bridge.py pilot","b_score bridge.py score "+sys.argv[2]])]
    sys.exit(0 if all(arms) else 1)
