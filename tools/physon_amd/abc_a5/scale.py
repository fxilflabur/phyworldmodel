"""Finite queue, unchanged launcher workers and project leases. Add workers only while independent work remains."""
from launch import *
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
    for attempt in range(450):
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
    def add(allowed):
        i=len(procs)
        name=f"{a.phase}-w{i}"
        cmd=[PY,"-Bu",str(LEASE),name,PY,"-Bu",str(W/"src/launch.py"),"--worker",name,"--phase",a.phase]
        env=dict(os.environ,P2_ALLOWED=",".join(allowed))
        with (logs/f"{name}.log").open("x") as log:
            procs.append((name,subprocess.Popen(cmd,cwd=W,env=env,stdout=log,stderr=subprocess.STDOUT)))
        time.sleep(.12)
    additions=[]
    for i in range(n):add(allowed)
    # Each process claims jobs under work.lock. Do not schedule work once the queue drains.
    while len(procs)<a.slots and any(p.poll() is None for _,p in procs):
        cur=json.loads((path/"queue.json").read_text())
        if sum(j["status"]=="pending" for j in cur["jobs"])<=1:break
        time.sleep(7)
        f=available()
        if not f:continue
        time.sleep(1.5)
        g=available()
        candidates={u:i for u,i in f.items() if g.get(u)==i}
        if not candidates:continue
        cur=json.loads((path/"queue.json").read_text())
        count=sum(j["status"]=="pending" for j in cur["jobs"])
        if count<=1:break
        slots=min(len(candidates),a.slots-len(procs),count-1)
        additions.append(dict(when=utc(),eligible=list(candidates.values()),added=slots,pending=count))
        print("ADD",additions[-1],flush=True)
        for _ in range(slots):add(candidates)
    codes={k:p.wait() for k,p in procs}
    elapsed=time.monotonic()-start_t
    q=json.loads((path/"queue.json").read_text())
    q.update(workers=len(procs),added=additions,codes=codes,finished=utc(),wall_s=elapsed)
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


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--phase",required=True)
    arg.add_argument("--slots",type=int,default=1)
    arg.add_argument("--jobs")
    arg.add_argument("--graph",default="")
    arg.add_argument("--worker")
    a=arg.parse_args()
    assert re.fullmatch("[a-z0-9_-]+",a.phase) and 1<=a.slots<=8
    assert not a.worker
    launch(a)
