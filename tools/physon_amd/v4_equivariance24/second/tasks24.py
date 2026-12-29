"""FT24R shares only the frozen primary inference sources and metadata."""
import os,sys
from pathlib import Path
from env24 import ROOT,sha,read

PRIMARY="0c3d97929a31a2a1b10b4f099e828ef16b62af385362eef65defcfe2c1ca6daf"
LOCK="a4d55d952b934c441c70199a75089fb73b2ec11f8416b41b317651d880bfe317"
SOURCE=ROOT/"source"/PRIMARY[:16]
sys.path.append(str(SOURCE))
if sha(SOURCE/"manifest.json")!=PRIMARY or sha(ROOT/"private/primary.json")!=LOCK:
    raise RuntimeError("Unrecognized primary")
for n,v in read(SOURCE/"manifest.json").items():
    assert sha(SOURCE/n)==v


def run(item):
    name=item["op"]
    if name in ("collect2","baseline2"):
        from cache_r24 import create
        return create(item)
    if name in ("timing2","fit2"):
        from learn_r24 import train
        return train(item)
    from test_r24 import evaluate
    return evaluate(item)
