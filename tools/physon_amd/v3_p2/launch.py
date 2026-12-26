"""Longest ready job first. Each worker holds the existing project flock via lease.py."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

W = Path(os.environ["W"])
LEASE = Path("/opt/explorations/runs/wm04-realscene02-pilot-20261225/source/lease.py")
PY = "/opt/explorations/venv/bin/python"
BASE=Path("/opt/explorations/logs")


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(f,obj):
    t=f.with_suffix(f".{os.getpid()}.tmp")
    t.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    t.replace(f)


def available():
    def query(t,keys):
        txt=subprocess.check_output(["nvidia-smi",f"--query-{t}={keys}","--format=csv,noheader,nounits"],text=True,timeout=20)
        return [[x.strip() for x in row.split(",")] for row in txt.splitlines() if row.strip()]
    busy={x[0] for x in query("compute-apps","gpu_uuid")}
    free={}
    for idx,uid,mem,load in query("gpu","index,uuid,memory.used,utilization.gpu"):
        files=[BASE/f"gpu-{idx}.{s}" for s in ("reserve","reserved","reservation")]
        if uid in busy or any(f.exists() for f in files) or int(mem)>=512 or int(load)>10:
            continue
        with (BASE/f"gpu-{idx}.lock").open("a") as fh:
            try:
                fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            free[uid]=int(idx)
    return free


def launch(a):
    assert hashlib.sha256(LEASE.read_bytes()).hexdigest()=="bc3fbcbce67d26921773bd188ba0e0fb85cc5d9cf0d2f5a3baecf3b29905d50a"
    jobs=[]
    for item in a.jobs.split(","):
        arm,s,est=item.split(":")
        assert re.fullmatch("[A-Za-z0-9_]+",arm)
        for ss in ([42,43,44,45,46] if s=="all" else [int(s)]):
            jobs.append(dict(name=f"{arm}_{ss}",arm=arm,seed=ss,est=int(est),status="pending"))
    jobs.sort(key=lambda j:-j["est"])
    assert len({j["name"] for j in jobs})==len(jobs)
    assert not (W/"records"/a.phase).exists()
    start=utc()
    for attempt in range(45):
        free=available()
        time.sleep(1.2)
        again=available()
        allowed={u:i for u,i in free.items() if again.get(u)==i}
        if allowed:
            break
        time.sleep(3)
    if not allowed:
        raise RuntimeError("no unreserved idle GPU")
    n=min(a.slots,len(allowed),len(jobs))
    path=W/"records"/a.phase
    path.mkdir()
    artifacts=[*sorted((W/"src").glob("*.py")),*sorted((W/"protocol").glob("*"))]
    q=dict(phase=a.phase,registered=start,eligible=list(allowed.values()),jobs=jobs,workers=n,
           sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in artifacts},
           graph=a.graph,astra_calls=0)
    write(path/"queue.json",q)
    print("REGISTER",a.phase,n,"workers",len(jobs),"jobs",utc(),flush=True)
    logs=W/"logs"
    procs=[]
    start_t=time.monotonic()
    for i in range(n):
        name=f"{a.phase}-w{i}"
        cmd=[PY,"-Bu",str(LEASE),name,PY,"-Bu",str(W/"src/launch.py"),"--worker",name,"--phase",a.phase]
        env=dict(os.environ,P2_ALLOWED=",".join(allowed))
        with (logs/f"{name}.log").open("x") as log:
            procs.append((name,subprocess.Popen(cmd,cwd=W,env=env,stdout=log,stderr=subprocess.STDOUT)))
        time.sleep(.12)
    codes={k:p.wait() for k,p in procs}
    elapsed=time.monotonic()-start_t
    q=json.loads((path/"queue.json").read_text())
    q.update(codes=codes,finished=utc(),wall_s=elapsed)
    receipt=[]
    for name in codes:
        state=W/"state"/name
        for kind in ("lock","release"):
            if (state/f"{kind}.json").exists():
                z=json.loads((state/f"{kind}.json").read_text())
                receipt.append(dict(worker=name,kind=kind,**z))
        if codes[name]:
            print(name,(logs/f"{name}.log").read_text()[-2200:],flush=True)
    q["leases"]=receipt
    write(path/"queue.json",q)
    ok=[j["name"] for j in q["jobs"] if j["status"]=="done"]
    print("END",a.phase,round(elapsed,2),"s",len(ok),"/",len(jobs),codes,flush=True)
    if any(codes.values()) or len(ok)!=len(jobs):
        raise RuntimeError("check recorded failed workers")


def work(a):
    slot=int(os.environ["WM04_SLOT"])
    uid=os.environ["CUDA_VISIBLE_DEVICES"]
    if uid not in os.environ["P2_ALLOWED"].split(","):
        # The lease provider may choose a newly freed device between registration and lock.
        # Retain the flock, require two further clean samples before torch is imported.
        import importlib.util
        spec=importlib.util.spec_from_file_location("held_lease",LEASE)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        extra=[]
        for _ in range(2):
            time.sleep(1.25)
            info=module.query_gpus()[slot]
            if not module.is_free(info) or info["uuid"]!=uid:
                raise RuntimeError("New assignment did not stay free")
            extra.append(dict(at=utc(),**info))
        write(W/"records"/a.phase/f"{a.worker}_recheck.json",dict(slot=slot,samples=extra))
    path=W/"records"/a.phase
    def update(prev=None,extra=None):
        with (path/"work.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            q=json.loads((path/"queue.json").read_text())
            for item in q["jobs"]:
                if prev is not None and item["name"]==prev:
                    item.update(extra)
                    item["finished"]=utc()
                    write(path/"queue.json",q)
                    return
                if prev is None and item["status"]=="pending":
                    item.update(status="running",worker=a.worker,slot=slot,started=utc())
                    write(path/"queue.json",q)
                    return item,q["graph"]
    while True:
        claim=update()
        if claim is None:
            return
        j,graph=claim
        name=j["name"]
        start=time.monotonic()
        print("START",name,utc(),flush=True)
        try:
            from common import setup,torch
            arm,seed=j["arm"],j["seed"]
            setup(seed)
            if arm=="cbench":
                import coarse
                data=coarse.load_data()
                res={k:coarse.bench(data,seed,k) for k in ("AP","A1")}
                del data
            elif arm in ("AP","AM","A1"):
                import coarse
                res=coarse.train(arm,seed,arm in graph.split("+"))
            else:
                import downstream
                res=downstream.execute(arm,seed,graph)
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()/2**20
            job_s=time.monotonic()-start
            write(path/f"{name}.json",dict(job=name,worker=a.worker,slot=slot,elapsed=job_s,peak_MiB=peak,
                 torch=torch.__version__,device=torch.cuda.get_device_name(),cuda=torch.version.cuda,result=res))
            update(name,dict(status="done",seconds=job_s,peak_MiB=peak))
            print("DONE",name,job_s,utc(),flush=True)
            del res
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        except BaseException as err:
            traceback.print_exc()
            update(name,dict(status="failed",seconds=time.monotonic()-start,error=type(err).__name__))
            raise


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--phase",required=True)
    arg.add_argument("--slots",type=int,default=1)
    arg.add_argument("--jobs")
    arg.add_argument("--graph",default="")
    arg.add_argument("--worker")
    a=arg.parse_args()
    assert re.fullmatch("[a-z0-9_-]+",a.phase) and 1<=a.slots<=8
    work(a) if a.worker else launch(a)
