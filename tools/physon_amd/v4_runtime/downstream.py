"""The lease owner spawns an isolated child on its one permitted physical GPU."""
import os
import subprocess
import sys
import json
from pathlib import Path


def execute(arm,seed,graph):
    assert arm=="verifyPackage" and seed==101 and os.environ.get("CUDA_VISIBLE_DEVICES")
    W=Path(os.environ["W"])
    env=os.environ.copy()
    env.pop("PYTHONPATH",None)
    env["TRITON_CACHE_DIR"]=str(W/"state/triton")
    args=[sys.executable,"-I","-B",str(W/"src/cuda_qa.py"),str(W),os.environ["S"]]
    result=subprocess.run(args,env=env,cwd=W,check=True,stdout=subprocess.PIPE,text=True)
    print(result.stdout,flush=True)
    return json.loads(result.stdout.splitlines()[-1])
