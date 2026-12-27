"""Elastic slots over the unchanged project launch/lease implementation.
One coordinator owns the queue until all children exit. No in-flight job may be reissued.
"""
import fcntl
import os
import sys
import hashlib
import time
import subprocess
import json
from pathlib import Path
from launch import W,LEASE,PY,available,utc,write
from plan14 import schedule_jobs,SOURCES


def matrix(phase):
    if phase=="score":
        return [("score"+str(s),j,est) for s,j,est in schedule_jobs()]
    if phase=="new":
        items=[("source"+str(s),j,90-i if j==0 else {11:4,13:2,14:2}[s])
                            for i,s in enumerate((13,14,11)) for j in range(len(SOURCES[s]))]
        return sorted(items,key=lambda x:-x[-1])
    raise ValueError(phase)


def run(phase):
    assert hashlib.sha256(LEASE.read_bytes()).hexdigest()=="bc3fbcbce67d26921773bd188ba0e0fb85cc5d9cf0d2f5a3baecf3b29905d50a"
    assert hashlib.sha256((W/"src/launch.py").read_bytes()).hexdigest()=="6e9695ebf4238210d06785df9eca43043dd1472b261b0360bb661ad738ee57c1"
    jobs=[dict(name=f"{arm}_{i}",arm=arm,seed=i,est=est,status="pending") for arm,i,est in matrix(phase)]
    assert len({q["name"] for q in jobs})==len(jobs)
    directory=W/"records"/phase
    directory.mkdir()
    start=time.monotonic()
    file=directory/"queue.json"
    script=[*sorted((W/"src").glob("*.py")),*sorted((W/"protocol").glob("*"))]
    sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in script}
    write(file,dict(phase=phase,registered=utc(),eligible=[],workers=0,jobs=jobs,sources=sources,
                    graph="",astra_calls=0,waves=[]))
    procs=[]
    def inspect():
        return json.loads(file.read_text())
    def pending():
        return sum(j["status"]=="pending" for j in inspect()["jobs"])
    def active():
        return sum(p.poll() is None for _,p in procs)
    last=-1
    while pending():
        count=pending()
        if count!=last:
            print("PENDING",phase,count,"running workers",active(),utc(),flush=True)
            last=count
        if any(p.poll() not in (None,0) for _,p in procs):
            break
        room=min(8-len(procs),count)
        # New workers help only if enough work remains to amortize startup and checks.
        if room<1 or (procs and count<=active() and active()):
            break
        first=available()
        time.sleep(1.25)
        again=available()
        allowed={uid:i for uid,i in first.items() if again.get(uid)==i}
        if allowed and pending():
            with (directory/"work.lock").open("a") as mutex:
                fcntl.flock(mutex,fcntl.LOCK_EX)
                q=inspect()
                addition=min(len(allowed),room,sum(j["status"]=="pending" for j in q["jobs"]))
                if addition and (not procs or pending()>active() or not active()):
                    q["eligible"]=sorted(set(q["eligible"])|set(allowed.values()))
                    q["waves"].append(dict(at=utc(),first=len(procs),count=addition,eligible=sorted(allowed.values()),
                                           pending=sum(j["status"]=="pending" for j in q["jobs"])))
                    q["workers"]+=addition
                    write(file,q)
                else:
                    addition=0
            for j in range(addition):
                name=f"{phase}-w{len(procs)}"
                argv=[PY,"-Bu",str(LEASE),name,PY,"-Bu",str(W/"src/launch.py"),"--worker",name,"--phase",phase]
                env=dict(os.environ,P2_ALLOWED=",".join(allowed))
                with (W/"logs"/(name+".log")).open("x") as log:
                    proc=subprocess.Popen(argv,cwd=W,env=env,stdout=log,stderr=subprocess.STDOUT)
                procs.append((name,proc))
                time.sleep(.15)
            print("CLAIM",addition,"workers",len(procs),utc(),flush=True)
        if len(procs)==8:
            break
        if pending():
            time.sleep(7.0 if procs else 4.)
    codes={k:p.wait() for k,p in procs}
    q=inspect()
    q.update(codes=codes,finished=utc(),wall_s=time.monotonic()-start)
    leases=[]
    for name,code in codes.items():
        for kind in ("lock","release"):
            f=W/"state"/name/(kind+".json")
            if f.exists():
                leases.append(dict(worker=name,kind=kind,**json.loads(f.read_text())))
        if code:
            print("NONZERO",name,(W/"logs"/(name+".log")).read_text()[-1800:],flush=True)
    q["leases"]=leases
    write(file,q)
    done=sum(j["status"]=="done" for j in q["jobs"])
    print("END",phase,done,len(jobs),q["wall_s"],codes,flush=True)
    assert done==len(jobs) and not any(codes.values())


if __name__=="__main__":
    run(sys.argv[1])
