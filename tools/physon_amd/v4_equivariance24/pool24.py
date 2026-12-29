"""One non-recurring, work-conserving queue of independent experiments. Hold the global GPU lock throughout."""
import json,os,sys,time,subprocess,hashlib,fcntl,threading,concurrent.futures
from pathlib import Path

BASE=Path(os.environ["RUN24"])
FAST=Path(os.environ["TEMP24"])
LEASE=Path("/opt/explorations/logs")
SRC=Path(__file__).resolve().parent
PARENT=FAST/"physon-continuity"


def record(f,x):
    with f.open("x",encoding="utf8") as fp:
        json.dump(x,fp,sort_keys=True,indent=2,allow_nan=False)
        fp.write("\n")


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def nvidia(i,field):
    return subprocess.check_output(["nvidia-smi","-i",str(i),"--query-"+field,"--format=csv,noheader,nounits"],
                                    timeout=30,text=True).strip()


def observe(i):
    uuid,m,u,p=[s.strip() for s in nvidia(i,"gpu=uuid,memory.used,utilization.gpu,power.draw").split(",")]
    return dict(time=time.time(),uuid=uuid,used=int(m),util=int(u),power=float(p))


def eligible(i,out):
    s=observe(i)
    active=bool(nvidia(i,"compute-apps=pid"))
    reserved=any("reserv" in p.name.lower() and str(i) in p.name for p in LEASE.iterdir())
    out.append(dict(s,process=active,booked=reserved))
    return not (active or s["util"]>0 or s["used"]>8 or reserved)


def worker_ready(run,tasks,i):
    checks=[]
    lease=(LEASE/f"gpu-{i}.lock").open("a+")
    held=False
    receipt=run/f"gpu-{i}"
    receipt.mkdir()
    details=dict(device=i,checks=checks,probe=time.time(),status="busy")
    try:
        if not eligible(i,checks):
            return "busy"
        try:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            held=True
        except BlockingIOError:
            return "locked"
        if not eligible(i,checks):
            return "busy"
        time.sleep(1.05)
        if not eligible(i,checks):
            return "busy"
        if not any(not (FAST/run.name/str(j)).exists() for j in range(len(tasks))):
            details["status"]="no_work"
            return "no_work"
        uuid=checks[-1]["uuid"]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER="PCI_BUS_ID",FT_RECEIPT=str(receipt),
                 FT_ROOT=str(PARENT),FT_PARENT=str(PARENT/"physon-followup"),
                 CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="3",OPENBLAS_NUM_THREADS="1",
                 MKL_NUM_THREADS="3",PYTHONDONTWRITEBYTECODE="1",TMPDIR=str(BASE/"scratch"),
                 XDG_CACHE_HOME=str(BASE/"scratch"),CUDA_CACHE_PATH=str(BASE/"scratch"/f"cuda{i}"))
        details["start"]=time.time()
        details["status"]="launched"
        with (receipt/"worker.log").open("x") as log,(receipt/"monitor.csv").open("x") as fp:
            mon=subprocess.Popen(["nvidia-smi","-i",str(i),"--query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw",
                                  "--format=csv,noheader,nounits","-lms","700"],stdout=fp,stderr=subprocess.STDOUT)
            try:
                p=subprocess.run([sys.executable,"-B","-u",str(SRC/"worker24.py"),str(run),str(i)],env=env,
                                 stdout=log,stderr=subprocess.STDOUT,cwd=SRC,stdin=subprocess.DEVNULL,pass_fds=(lease.fileno(),))
                details.update(rc=p.returncode,end=time.time(),status="success" if p.returncode==0 else "error")
            finally:
                mon.terminate()
                mon.wait(timeout=10)
        return details["status"]
    except Exception as exc:
        details.update(status="error",error=str(exc))
        return "error"
    finally:
        if held:
            fcntl.flock(lease,fcntl.LOCK_UN)
        lease.close()
        details["released"]=time.time()
        record(receipt/"lease.json",details)


def main():
    os.umask(0o077)
    tag=sys.argv[1]
    assert tag.replace("_","").isalnum()
    devices=list(map(int,sys.argv[2].split(",")))
    assert len(set(devices))==len(devices) and all(0<=i<8 for i in devices)
    tasks=json.loads(sys.argv[3])
    assert tasks and len(tasks)>=len(devices) and len(set(map(lambda t:json.dumps(t,sort_keys=True),tasks)))==len(tasks)
    assert (PARENT/"inventory.json").is_file()
    for name,d in read(SRC/"manifest.json").items():
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==d
    run=BASE/"records"/tag
    run.mkdir()
    (FAST/tag).mkdir()
    t=time.time()
    record(run/"plan.json",dict(version=SRC.name,devices=devices,tasks=tasks,start=t))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as q:
        jobs=[q.submit(worker_ready,run,tasks,i) for i in devices]
        status=[future.result() for future in jobs]
    done=[i for i in range(len(tasks)) if (run/f"ok-{i:04d}.json").exists()]
    ok=len(done)==len(tasks) and "error" not in status
    record(run/"done.json",dict(tasks=len(tasks),completed=done,status=status,end=time.time(),ok=ok))
    print(tag,status,len(done),len(tasks),round(time.time()-t,2),flush=True)
    return 0 if ok else (1 if "error" in status else 77)
if __name__=="__main__":
    sys.exit(main())
