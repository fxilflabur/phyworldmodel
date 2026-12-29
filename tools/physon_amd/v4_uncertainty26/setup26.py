"""Shared runtime. CPU reproduction of the published scores uses only verify26.py."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import contextlib
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("RUN26",HERE.parent)).resolve()
PARENT=Path(os.environ.get("PARENT26",ROOT/"physon-continuity")).resolve()
RUN=Path(os.environ.get("FT_RECEIPT",ROOT))
SPACE=202612296
SEEDS=tuple(range(101,109))
STAGES=("pilot","train","dev","tune","show","test","repeat","debug","challenge","train2","dev2")
SHAPES=("base","short","medium","square","notch","joint","blank","swap","held")
if not __debug__:
    raise RuntimeError("Keep assertions enabled")


def sha(f):
    h=hashlib.sha256()
    with Path(f).open("rb") as stream:
        for data in iter(lambda:stream.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def jsonread(f):
    return json.loads(Path(f).read_text(encoding="utf8"))


def jsonwrite(f,d):
    f=Path(f)
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open("x",encoding="utf8") as stream:
        json.dump(d,stream,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=2)
        stream.write("\n")


def checkpoint(path,z):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream:
        torch.save(z,stream)
    return sha(path)


def sync():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


@contextlib.contextmanager
def watch(name,n=0,**info):
    sync()
    if torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    yield
    sync()
    secs=time.monotonic()-start
    row=dict(stage=name,n=n,seconds=secs,rate=n/secs,**info)
    if torch.cuda.is_initialized():
        row.update(peak_mib=torch.cuda.max_memory_allocated()/1048576,
                   reserved_mib=torch.cuda.max_memory_reserved()/1048576)
    print("COST",json.dumps(row),flush=True)
    with (RUN/"timing.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(row)+"\n")


def boot(device="cuda",seeds=(101,)):
    if device=="cuda":
        assert os.environ.get("FT_RECEIPT") and os.environ.get("CUDA_VISIBLE_DEVICES") in ("6","7")
        assert torch.cuda.device_count()==1
    sys.path.insert(0,str(PARENT))
    import portable23
    assert Path(portable23.__file__).resolve()==PARENT/"portable23.py"
    portable23.boot()
    from common import runtime
    apps={s:runtime(s,device) for s in seeds}
    return apps


def motion(app):
    from tune_r import load_model
    meta=jsonread(PARENT/"private/recovery/lock.json")
    return load_model(app.seed,meta["weights"],str(app.device)),meta["settings"]["learned"]


def claim(group,items):
    """Longer items are listed first. A failed claim stays visible for manual review."""
    home=ROOT/"queue"/group
    home.mkdir(parents=True,exist_ok=True)
    for key,work in items:
        if (ROOT/"hold").exists():
            return
        token=home/str(key)
        try:
            token.mkdir()
        except FileExistsError:
            continue
        jsonwrite(token/"start.json",dict(run=RUN.name,work=work,start=time.time()))
        yield work
        jsonwrite(token/"end.json",dict(end=time.time()))


def archive_job(f):
    return dict(name=f.name,sha=sha(f),bytes=f.stat().st_size)
