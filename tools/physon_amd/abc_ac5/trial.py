"""Immutable run identity and receipts for J5. No access to other runs."""
import json, hashlib, os, time, io
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

LINE = "j"
W = Path(os.environ["W"])
S = Path(os.environ["S"])
BASE = Path(os.environ["FT_BASE"])
RECORD = W/"records"
ARCHIVE_HASH = "d76e7b652dc3c1380a0983e7dad19e8fb37413111c17cce7986a31aaaf80f461"
STEPS = (76,128)
SEEDS = tuple(range(101,109))
PREFIX = 100200000
SPLIT = {"fit":0, "dev":100000, "cal":200000, "test":300000, "low":400000,
         "place":500000, "width":600000, "bench":700000, "sweep":800000,"policy":1000000,"policydev":1100000,"check":1200000,"twins":1300000, "both":900000, "notch":1400000,"novel":1500000, "jointdev":1600000,"extra":1700000,"calstop":1800000,"noise":1900000}


SPLIT.update(blank=2000000,mesh=2100000,deform=2200000,probe=2300000,fine=2400000,paired=2500000)
TRANSFER_HASH="93289983aad181287f8d3e9afdb659eb9c20910917c25f93406df12f5a83a038"
TRANSFER_LOCK="61cd96812e07ff77bb7abdf729083ee6d5e35325c57161eef88970f5611c84f5"
TRANSFER=BASE.parent/"physon-transfer"


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def dump(p,obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
    return digest(p)


def source():
    return {str(f.relative_to(W)):digest(f) for group in ("src","protocol")
            for f in sorted((W/group).glob("*")) if f.is_file()}


def prior(m,seed,train=False):
    import torch
    from transformer4 import FullTransformer
    import world4
    world4.strict()
    path=BASE/f"weights/ft2_{seed}.pt"
    manifest=read(BASE/"manifest.json")
    assert seed in SEEDS
    net=FullTransformer("C")
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"),strict=True)
    net.requires_grad_(train).train(train).to(m.device)
    assert sum(p.numel() for p in net.parameters())==43060
    limits={at:float(manifest["controls"]["ft2"][str(seed)][str(at)]["limit"]) for at in STEPS}
    return net,limits


def now():
    import torch
    torch.cuda.synchronize()
    return time.perf_counter()


def profile(fn,n,batch,warm,reps):
    import torch
    for i in range(warm):
        fn(i)
    now()
    torch.cuda.reset_peak_memory_stats()
    start=now()
    secs=[]
    for i in range(reps):
        t=now()
        fn(i+warm)
        secs.append(now()-t)
    elapsed=now()-start
    return dict(batch=batch,warm=warm,reps=reps,valid_cases=n*reps,wall_s=elapsed,
                rate=n*reps/elapsed,median_s=float(np.median(secs)),p95_s=float(np.quantile(secs,.95)),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=secs)


def weightfile(label,seed):
    return S/"models"/f"{label}_{seed}.pt"


def saveweight(model,label,seed,meta):
    import torch
    p=weightfile(label,seed)
    with p.open("xb") as f:
        torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},meta=meta),f)
    return {p.name:digest(p)}


def weight(label,seed):
    import torch
    p=weightfile(label,seed)
    assert digest(p)==read(RECORD/"lock.json")["weights"][p.name]
    return torch.load(p,weights_only=True,map_location="cpu")


def save_rows(label,rows):
    import csv
    import gzip
    assert rows
    keys=tuple(rows[0])
    data=io.StringIO()
    w=csv.DictWriter(data,fieldnames=keys,lineterminator="\n")
    w.writeheader()
    for row in rows:
        assert set(row)==set(keys)
        w.writerow(row)
    raw=data.getvalue().encode()
    path=RECORD/"tables"/(label+".csv.gz")
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        f.write(gzip.compress(raw,compresslevel=5,mtime=0))
    return dict(table=path.name,sha=digest(path),rows=len(rows))


def inherited():
    path=W.parents[1]/"inherited"
    return {f.name:digest(f) for f in sorted(path.glob("*.pt"))}


def checkout():
    manifest=read(BASE/"manifest.json")
    return dict(transfer=TRANSFER_HASH if LINE!="b" else None,transfer_lock=TRANSFER_LOCK if LINE!="b" else None,inherited=inherited(),archive=ARCHIVE_HASH,mesh=digest(BASE/"mesh.npz"),
                engine={p.name:digest(p) for p in sorted((BASE/"engine").glob("*.py"))},
                weights={s:digest(BASE/f"weights/ft2_{s}.pt") for s in SEEDS},
                manifest=digest(BASE/"manifest.json"))


def lock(weights,settings):
    assert not (RECORD/"lock.json").exists()
    for fname,h in weights.items():
        assert digest(S/"models"/fname)==h
    return dump(RECORD/"lock.json",dict(stage=LINE,at=utc(),seeds=SEEDS,settings=settings,prior=checkout(),
                program=source(),splits=SPLIT,prefix=PREFIX,weights=weights,astra_calls=0))


def locked():
    rec=read(RECORD/"lock.json")
    assert rec["stage"]==LINE and rec["program"]==source()
    assert rec["prior"]==json.loads(json.dumps(checkout()))
    return rec["settings"]


def rng(split,i):
    if split in ("test","low","place","width","both","twins","notch","novel","noise","mesh","deform","blank","fine","paired"):
        assert (RECORD/"lock.json").is_file(), "holdout is locked"
    assert 0<=i<100000
    return np.random.default_rng(PREFIX+SPLIT[split]+i)
