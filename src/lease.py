"""Single-device guard for WM04. The lock stays inherited if its supervisor goes away."""
import os,sys,time,subprocess,fcntl,datetime,json,threading
from pathlib import Path
W=Path(os.environ["W"])
BASE=Path("/opt/explorations")
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def gpu():
    def query(ty,keys):
        z=subprocess.check_output(["nvidia-smi",f"--query-{ty}={keys}","--format=csv,noheader,nounits"],timeout=30,text=True)
        return [[v.strip()for v in r.split(",")]for r in z.splitlines() if r.strip()]
    busy={x[0] for x in query("compute-apps","gpu_uuid")}
    return {int(i):dict(uuid=uid,memory=int(m),load=int(u),process=uid in busy,
        reserved=any((BASE/f"logs/gpu-{i}.{s}").exists()for s in ("reserve","reserved","reservation")))for i,uid,m,u in query("gpu","index,uuid,memory.used,utilization.gpu")}
def free(info):return not info['process']and not info['reserved'] and info['memory']<512 and info['load']<=10
def invoke(name,args):
    path=W/'state'/name
    path.mkdir()
    def save(f,v):(path/f).write_text(json.dumps(v,indent=2))
    save('request.json',dict(at=now(),cmd=[Path(v).name if v.startswith('/')else v for v in args]))
    for k in range(120):
        try:info=gpu()
        except subprocess.TimeoutExpired:time.sleep(2);continue
        for i,z in info.items():
            if not free(z):continue
            with (BASE/f'logs/gpu-{i}.lock').open('a')as fh:
                try:fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                try:q=gpu()[i]
                except subprocess.TimeoutExpired:continue
                if not free(q)or z['uuid']!=q['uuid']:continue
                cache=W/'cache';home=cache/name;home.mkdir(exist_ok=True)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=q['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',WM04_SLOT=str(i),PYTHONNOUSERSITE='1',HOME=str(home),XDG_CACHE_HOME=str(cache/'xdg'),XDG_CONFIG_HOME=str(home/'config'),WARP_CACHE_PATH=str(cache/'warp'),GS_CACHE_DIR=str(cache/'gs'),QD_CACHE_HOME=str(cache/'qd'),TORCH_HOME=str(cache/'torch'),BLENDER_USER_CONFIG=str(home/'blender'))
                t=time.monotonic();save('lock.json',dict(at=now(),gpu=i,before=z,after=q));samples=[];rc=-1
                stop=threading.Event()
                def monitor():
                    while not stop.wait(1.3):
                        try:
                            line=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
                            samples.append([time.monotonic()-t]+[int(a) for a in line.strip().split(',')])
                        except Exception:pass
                thread=threading.Thread(target=monitor,daemon=True);thread.start()
                try:
                    p=subprocess.Popen(args,cwd=W,env=env,pass_fds=(fh.fileno(),))
                    rc=p.wait()
                finally:
                    stop.set();thread.join(11)
                    save('samples.json',samples)
                    save('release.json',dict(at=now(),gpu=i,code=rc,seconds=time.monotonic()-t,peak_MiB=max((v[1] for v in samples),default=None)))
                return rc
        time.sleep(4)
    raise RuntimeError('no free device')
if __name__=='__main__':sys.exit(invoke(sys.argv[1],sys.argv[2:]))
