"""One locked read. The parent holds truth for scoring. Inference workers receive only causal inputs and frozen weights."""
import os,sys,datetime,time,hashlib,json,math,subprocess,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from briefs import read,put,sha
from learn import load_array,GRU,parse,frozen_inputs,now,W,A,Q,S
from design import alljobs,SEEDS,SIZES,WIDTHS,ARMS
from metrics import decide,coverage,rule,measure,direction
from dispatch import files_ok,check_lock
from lease import gpu
J=alljobs()
def snap():
    g=gpu();slots=[];own=[]
    for i in range(8):
        with (Path(os.environ['BASE'])/'logs'/f'gpu-{i}.lock').open('a')as fh:
            try:fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB);slots.append(i)
            except BlockingIOError:pass
    for pid in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).split():
        try:
            if Path('/proc',pid,'cwd').resolve().is_relative_to(W):own.append(pid)
        except OSError:pass
    assert not own
    return dict(at=now(),project=own,free_locks=slots,other_gpu_process_slots=[i for i,k in g.items()if k['process']])
def gather():
    check_lock();files_ok()
    meta=read(A/'locked.json')
    assert meta['protocol']==sha(W/'cases/freeze.json') and meta['training']==sha(A/'train-freeze.json')
    assert set(meta['models'])==set(J)
    data=read(A/'production.json')
    dev={};leases=[];card=0
    for key in J:
        st=W/'state'/key;lock=read(st/'lock.json');release=read(st/'release.json')
        assert lock['gpu']==release['gpu']and release['code']==0
        for side in ['before','after']:
            k=lock[side];assert not k['process'] and not k['reserved'] and k['memory']<512 and k['load']<=10
        f=A/'runs'/key/'complete.json';assert meta['models'][key]['record']==sha(f) and meta['models'][key]['weights']==sha(S/'models'/(key+'.pt'))
        d=read(f);dev[key]=d['dev']
        leases.append(dict(tag=key,acquired=lock['at'],first=d['first']['time'],end=release['at'],gpu=release['gpu'],seconds=release['seconds'],memory=release['peak_MiB'],
                           samples=len(read(st/'samples.json')),claim=read(st/'request.json')['at'],code=release['code']))
        card+=release['seconds']
    assert card<14400
    for slot in range(8):
        z=sorted([r for r in leases if r['gpu']==slot],key=lambda r:r['acquired'])
        assert all(p['end']<=q['acquired'] for p,q in zip(z,z[1:]))
    shots=[snap()];time.sleep(1.5);shots.append(snap())
    put(A/'resources.json',dict(seconds=card,leases=leases,snapshots=shots))
    return data,dev
def init():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
@torch.inference_mode()
def predict(key):
    # No labels in the arguments or the forward function.
    arm,n,width,seed=parse(key);model=GRU(width,arm)
    model.load_state_dict(torch.load(S/'models'/(key+'.pt'),weights_only=True,map_location='cpu'))
    model.eval()
    x=frozen_inputs(X,arm,seed+60000)
    assert np.array_equal(x[:,:16,:,:-1],X[:,:16,:,:-1])
    if arm=='S':
        assert np.array_equal(np.sort(x[:,:16,0,-1].reshape(-1,4),axis=1),np.sort(X[:,:16,0,-1].reshape(-1,4),axis=1))
    inputs=torch.from_numpy(np.concatenate([x.reshape(-1,144,28),RX.reshape(-1,144,28)],axis=0))
    out=torch.cat([model(v)for v in inputs.split(128)]).numpy()
    assert np.isfinite(out).all()
    pred=out[:-6].reshape(len(x),23,144,7);reg=out[-6:].reshape(3,2,144,7)
    check=0.
    if arm=='C':
        check=float(max(np.max(np.abs(pred[:,i*4:i*4+4]-pred[:,i*4:i*4+1]))for i in range(4)))
        assert check<1e-4
    dest=S/'pred'/(key+'.npy')
    with dest.open('xb')as f:np.save(f,out)
    return key,sha(dest),check
def regression(pred,t):
    actual=t[:,1,-1,4]-t[:,0,-1,4]
    eff=pred[:,1,-1,4]-pred[:,0,-1,4]
    return [dict(group=k,true=float(v),prediction=float(p),right=bool(direction(np.asarray(v))==direction(np.asarray(p))),
                 strict_sign=bool(v*p>0))for k,v,p in zip((21,25,27),actual,eff)]
def main():
    global X,RX
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    production,dev=gather()
    # The scoring module and thresholds were signed before data production.
    put(A/'opening.json',dict(open=now(),locked=sha(A/'locked.json'),code=sha(__file__),scorer=sha(W/'src/metrics.py'),jobs=len(J)))
    X,Y,tick,diagnostic=load_array('test',production['parts']['test']['sha'])
    RX,RY,rt=load_array('reg',production['reg'])
    assert X.shape==(192,23,144,28) and Y.shape==(192,23,144,7) and RX.shape==(3,2,144,28)
    q=coverage(Y,tick)
    q['over_depth']=int((diagnostic[:,:,1]>=.02).sum());q['max_depth']=float(diagnostic[:,:,1].max())
    q['depth_by_slot']=(diagnostic[:,:,1]>=.02).sum(0).tolist()
    q['contact_median_kNs']=[float(np.median(diagnostic[:,k,2])/1000)for k in (20,21,22)]
    put(A/'test-panel.json',q)
    print('HOLDOUT',q,flush=True)
    record={};checks={};reg={};files={}
    # Child process inference uses a frozen module in eval mode and independent CPU workers.
    with ProcessPoolExecutor(max_workers=12,initializer=init)as pool:
        for key,digest,check in pool.map(predict,J):
            path=S/'pred'/(key+'.npy');files[key]=dict(sha=digest,bytes=path.stat().st_size)
            assert digest==sha(path)
            p=np.load(path,allow_pickle=False)
            rec=measure(p[:-6].reshape(192,23,144,7),Y,tick)
            reg[key]=regression(p[-6:].reshape(3,2,144,7),RY)
            checks[key]=check;record[key]=rec
            put(A/'runs'/key/'scores.json',rec)
            print('SCORED',key,flush=True)
    ref=rule(Y)
    put(A/'rule.json',ref);put(A/'regression.json',reg)
    verdict=decide(record,ref,q['ok']and production['parts']['fit']['coverage']['ok'],dev)
    put(A/'decision.json',verdict)
    put(A/'closed.json',dict(at=now(),verdict=verdict['verdict'],control_diff=checks,predictions=files,files={str(v.relative_to(A)):sha(v)for v in A.rglob('*.json')if v.is_file()}))
    print('VERDICT',verdict['verdict'],verdict['gates'],verdict['regressions'])
if __name__=='__main__':main()
