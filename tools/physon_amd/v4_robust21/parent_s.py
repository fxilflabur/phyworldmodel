"""Load the immutable original release in a separate process and namespace."""
import sys,os,hashlib
from pathlib import Path
BASE=Path(os.environ["FT_ROOT"])
VERSION="3e6234ccf40324201ca8e5e5bec2ff59436fceb2210b51ef3a776ab9e1ad83ce"
PRIMARY="b5557a9a1fab6526526429ae9f450dd948bc74ecd1c9c9b864542a3928627db4"
P=Path(os.environ.get("FT_BASE",BASE/"bundles"/VERSION[:16]))
sys.path.insert(0,str(P))
from common import ROOT,RECEIPT,runtime,numpy,save,sha,SEEDS,read,write,load,solid,estimate,timed,sync,cat
assert __debug__ and sha(P/"sources.json")==VERSION
for f,h in read(P/"sources.json").items():
    assert sha(P/f)==h
WORK=BASE/"private"/"robust"
SOURCE=Path(__file__).resolve().parent
