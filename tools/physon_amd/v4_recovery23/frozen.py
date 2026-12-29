"""Use the exact FT21–23 primary sources, separately from this independent follow-up."""
import os,sys,hashlib
from pathlib import Path
PRIOR="3e6234ccf40324201ca8e5e5bec2ff59436fceb2210b51ef3a776ab9e1ad83ce"
BASE=Path(os.environ["FT_ROOT"])
P=Path(os.environ.get("FT_BASE",BASE/"bundles"/PRIOR[:16]))
if hashlib.sha256((P/"sources.json").read_bytes()).hexdigest()!=PRIOR:
    raise RuntimeError("Expected the primary FT21-23 release")
sys.path.insert(0,str(P))
from common import ROOT,RECEIPT,runtime,numpy,save,sha,SEEDS,read,write,load,solid,estimate,timed,sync,cat,SHAPES
if not __debug__:
    raise RuntimeError("Keep all checks enabled")
for k,v in read(P/"sources.json").items():
    assert sha(P/k)==v,k
WORK=BASE/"private"/"recovery"
HERE_R=Path(__file__).resolve().parent
