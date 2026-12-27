"""Expand the pinned score queue on newly free leases. Never change running work.

Each new worker takes only the first pending job under the launcher's existing
flock. Results retain their original job namespace. Separate lease receipts
refer to those same names, not additional copies of the scored cases.
"""
import os
import fcntl
import hashlib
import json
import time
import sys
import subprocess
import traceback
import importlib.util
from pathlib import Path

W=Path(os.environ["W"])
sys.path.insert(0,str(W/"src"))
from launch import available,write,utc,LEASE,PY
HERE=Path(__file__).resolve()
BASE=W/"records"
ORIGINAL=BASE/"score"
NAME="extra"
TAIL=12


def read(f):
    return json.loads(f.read_text())


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check():
    assert digest(LEASE)=="bc3fbcbce67d26921773bd188ba0e0fb85cc5d9cf0d2f5a3baecf3b29905d50a"
    assert digest(BASE/"lock.json")=="a09e50f99b8c5aaa0a388bdd5910501f276b65197c50fc408786ac259315b22d"
    for k,h in read(BASE/"lock.json")["programs"].items():
        assert digest(W/k)==h
    q=read(ORIGINAL/"queue.json")
    assert len(q["jobs"])==48 and q["phase"]=="score" and q["workers"]==1
    assert not q.get("finished")
    return q


def lease_worker(name):
    check()
    slot=int(os.environ["WM04_SLOT"])
    uid=os.environ["CUDA_VISIBLE_DEVICES"]
    if uid not in os.environ["P2_ALLOWED"].split(","):
        spec=importlib.util.spec_from_file_location("held_lease",LEASE)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        probes=[]
        for _ in range(2):
            time.sleep(1.25)
            info=module.query_gpus()[slot]
            if not module.is_free(info) or info["uuid"]!=uid:
                raise RuntimeError("new assignment is busy")
            probes.append(dict(at=utc(),**info))
        write(BASE/NAME/f"{name}_recheck.json",dict(slot=slot,samples=probes))
    def update(job=None,extra=None):
        with (ORIGINAL/"work.lock").open("a") as fp:
            fcntl.flock(fp,fcntl.LOCK_EX)
            q=read(ORIGINAL/"queue.json")
            assert not q.get("finished")
            if job is not None:
                item=next(k for k in q["jobs"] if k["name"]==job)
                assert item["status"]=="running" and item["worker"]==name
                item.update(extra)
                item["finished"]=utc()
                write(ORIGINAL/"queue.json",q)
                return
            remaining=[v for v in q["jobs"] if v["status"]=="pending"]
            # The original owner drains the last small tasks and finalizes the parent receipt.
            if len(remaining)<=TAIL:
                return
            item=remaining[0]
            assert not (ORIGINAL/(item["name"]+".json")).exists()
            item.update(status="running",worker=name,slot=slot,started=utc())
            write(ORIGINAL/"queue.json",q)
            return item,q["graph"]
    from common import setup,torch
    import downstream
    import gc
    while True:
        claim=update()
        if claim is None:
            break
        item,graph=claim
        job=item["name"]
        tic=time.monotonic()
        try:
            setup(item["seed"])
            print("START",job,utc(),flush=True)
            result=downstream.execute(item["arm"],item["seed"],graph)
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()/2**20
            seconds=time.monotonic()-tic
            write(ORIGINAL/(job+".json"),dict(job=job,worker=name,slot=slot,elapsed=seconds,peak_MiB=peak,
                 torch=torch.__version__,device=torch.cuda.get_device_name(),cuda=torch.version.cuda,result=result))
            update(job,dict(status="done",seconds=seconds,peak_MiB=peak))
            print("DONE",job,seconds,utc(),flush=True)
            del result
            gc.collect()
            torch.cuda.empty_cache()
        except BaseException as err:
            traceback.print_exc()
            update(job,dict(status="failed",seconds=time.monotonic()-tic,error=type(err).__name__))
            raise


def expand():
    orig=check()
    pending=sum(x["status"]=="pending" for x in orig["jobs"])
    assert pending>TAIL+1 and not (BASE/NAME).exists()
    for _ in range(18):
        a=available()
        time.sleep(1.3)
        b=available()
        eligible={k:v for k,v in a.items() if b.get(k)==v}
        if eligible:
            break
        time.sleep(2)
    if not eligible:
        print("NO FREE DEVICES, original queue continues")
        return
    n=min(len(eligible),8-orig["workers"],pending-TAIL)
    directory=BASE/NAME
    directory.mkdir()
    sources=dict(orig["sources"])
    sources[HERE.name]=digest(HERE)
    q=dict(phase=NAME,registered=utc(),workers=n,eligible=list(eligible.values()),jobs=[],sources=sources,
           graph=orig["graph"],parent="score",initial_pending=pending,tail=TAIL,astra_calls=0)
    write(directory/"queue.json",q)
    start=time.monotonic()
    processes={}
    print("RESERVE",n,"additional workers, same 48 score jobs",utc(),flush=True)
    for i in range(n):
        w=f"{NAME}-w{i}"
        with (W/"logs"/(w+".log")).open("x") as log:
            args=[PY,"-Bu",str(LEASE),w,PY,"-Bu",str(HERE),w]
            processes[w]=subprocess.Popen(args,cwd=W,env=dict(os.environ,P2_ALLOWED=",".join(eligible)),
                                          stdout=log,stderr=subprocess.STDOUT)
        time.sleep(.12)
    codes={k:v.wait() for k,v in processes.items()}
    leased=[]
    for w in codes:
        for kind in ("lock","release"):
            leased.append(dict(worker=w,kind=kind,**read(W/"state"/w/(kind+".json"))))
    owned=[v for v in read(ORIGINAL/"queue.json")["jobs"] if v.get("worker") in codes]
    q.update(codes=codes,leases=leased,finished=utc(),wall_s=time.monotonic()-start,claimed=owned)
    write(directory/"queue.json",q)
    print("CLOSED",codes,len(owned),"uniquely claimed",flush=True)
    assert not any(codes.values()) and all(v["status"]=="done" for v in owned)


if __name__=="__main__":
    if len(sys.argv)==2:
        lease_worker(sys.argv[1])
    else:
        expand()
