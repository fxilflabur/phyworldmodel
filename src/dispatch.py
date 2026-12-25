"""Admission control for exactly one pre-registered matrix. First pilot is a real counted grid job."""
from briefs import read,put,sha
from design import alljobs,STEPS
from lease import gpu,free,now,invoke
from pathlib import Path
import os,sys,subprocess,time,fcntl,datetime,shutil
W=Path(os.environ['W']);B=Path(os.environ['BASE']);S=Path(os.environ['S']);A=W/'out'
J=alljobs()
def files_ok():
    assert sha(W/'cases/freeze.json')=='0d5b80510b1f45797951761c90348c666316806d781fdb2c13eeab7361df255b'
    meta=read(W/'cases/freeze.json')
    for n,h in meta['files'].items():assert sha(W/n)==h
    assert J==read(W/'cases/design.json')['jobs']and len(set(J))==36
def pre():
    files_ok()
    data=read(A/'production.json')
    assert data['code']==sha(W/'src/export.py') and not read(A/'failures.json')
    assert data['parts']['fit']['small']['ok'] and all(data['parts'][k]['coverage']['ok'] for k in ['fit','dev'])
    assert all([t['key']for t in pack['sources']]==read(W/'cases/design.json')['splits'][k]['keys']for k,pack in data['parts'].items())
    assert shutil.which('timeout')=='/usr/bin/timeout'
    (A/'runs').mkdir()
    put(A/'allowed.json',{k:data['parts'][k]['sha'] for k in ('fit','dev')})
    (A/'allowed.json').chmod(0o400)
    paths=['cases/freeze.json','src/learn.py','src/dispatch.py','out/production.json','out/allowed.json','src/lease.py']
    put(A/'train-freeze.json',dict(at=now(),devices=gpu(),jobs=J,files={p:sha(W/p)for p in paths},upper_per_job=380,max_gpu_seconds=14400))
    (A/'train-freeze.json').chmod(0o400)
def check_lock():
    lock=read(A/'train-freeze.json')
    assert all(sha(W/k)==t for k,t in lock['files'].items())
def worker(name):
    assert name in J;check_lock()
    return invoke(name,['/usr/bin/timeout','--signal=TERM','--kill-after=4s','347s',sys.executable,'-Bu','src/learn.py',name])
def start(tag):
    with (W/'logs'/(tag+'.log')).open('x')as f:
        p=subprocess.Popen([sys.executable,'-Bu',__file__,'one',tag],cwd=W,stdout=f,stderr=subprocess.STDOUT)
    print('start',now(),tag,p.pid,flush=True)
    return p
def status(tag):
    p=W/'state'/tag/'release.json'
    if not p.is_file():return None
    r=read(p)
    assert r['seconds']<=380
    if r['code']==0:
        j=read(A/'runs'/tag/'complete.json')
        assert j['steps']==STEPS and j['first']['max_change']>0 and j['job']==tag and j['peak_norm']<1000
    return r
def idle():
    slots=[]
    for i,info in gpu().items():
        if not free(info):continue
        with (B/'logs'/f'gpu-{i}.lock').open('a')as fh:
            try:fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            slots.append(i)
    return slots
def pilot():
    pre()
    assert len(list((W/'state').iterdir()))==0
    p=start(J[0]);success=p.wait()==0
    print('pilot',success,status(J[0]))
    assert success
def pool():
    files_ok();check_lock()
    base=status(J[0]);assert base['code']==0
    assert len(list((W/'state').iterdir()))==1
    put(A/'dispatch.json',dict(at=now(),limit=14400,slots=idle(),held_per_job=380,first=base))
    todo=list(J[1:]);done={J[0]:base};active={};start_time=time.monotonic()
    while active or todo:
        for name,p in list(active.items()):
            if p.poll()is None:continue
            rec=status(name);done[name]=rec
            print('exit',now(),name,p.returncode,rec,flush=True)
            del active[name]
        if todo and len(active)<8 and time.monotonic()-start_time<14400:
            try:space=min(8-len(active),len(idle()))
            except subprocess.TimeoutExpired:space=0
            for _ in range(space):
                if not todo:break
                cost=sum((q or {}).get('seconds',380)for q in done.values())
                assert cost+380*(1+len(active))<14400
                tag=todo.pop(0);active[tag]=start(tag)
        if time.monotonic()-start_time>=14400:break
        if active or todo:time.sleep(2.5)
    put(A/'pool.json',dict(done=done,todo=todo,outstanding=list(active),at=now()))
    assert len(done)==36 and all(t and t['code']==0 for t in done.values())
    seal()
def seal():
    check_lock();files_ok()
    models={};cohorts={};draws={}
    for tag in J:
        assert status(tag)['code']==0
        f=A/'runs'/tag/'complete.json';d=read(f)
        assert d['sha']==sha(S/'models'/(tag+'.pt')) and d['curve']==sha(f.with_name('curve.jsonl'))
        assert d['code']==sha(W/'src/learn.py')and d['parameters']!=d['initial']
        assert d['initial']==cohorts.setdefault((d['seed'],d['width']),d['initial'])
        assert d['sampling']==draws.setdefault((d['seed'],d['n']),d['sampling'])
        models[tag]=dict(weights=d['sha'],record=sha(f))
    put(A/'locked.json',dict(at=now(),models=models,training=sha(A/'train-freeze.json'),protocol=sha(W/'cases/freeze.json')))
    (A/'locked.json').chmod(0o400)
    print('LOCKED',now(),len(models))
if __name__=='__main__':
    if sys.argv[1]=='one':sys.exit(worker(sys.argv[2]))
    elif sys.argv[1]=='pilot':pilot()
    elif sys.argv[1]=='pool':pool()
    else:raise ValueError()
