"""One mechanical input pass. Keep held arrays private until lock; carry compact L1 states on the server."""
import os,sys,time,math,hashlib,json,random,pathlib,copy,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from dynamics import run,ir
from briefs import sha,read,h,put
from design import make,SPLITS,ROWS
from metrics import coverage
from pathlib import Path
W=Path(os.environ['W']);S=Path(os.environ['S']);Q=S/'corpus'
def physical(v):
    q=dict(v['spec'],color='teal');c=v['inputs']
    a=ir(q,unlock=c['unlock'],cameras=())
    a={k:a[k]for k in ('version','units','parts','spec','blocks','control','clock')}
    a['spec'].pop('color');a['control'].update(brake_time_s=c['duration'],accelerate_s=7.,stop_s=4.65)
    items=[]
    for k in range(23):
        r=copy.deepcopy(a)
        strength=v['strengths'][k%4]if k<16 else (None if k<20 else v['strengths'][-1])
        speed=c['speeds'][k//4] if k<16 else c['speeds'][k-16] if k<20 else c['speeds'][0]if k!=22 else c['slow']
        r['control'].update(break_threshold_N=strength,initial_m_s=speed)
        if k in (20,21):
            left=min(f['center'][1]-f['size'][1]*.5 for f in r['blocks'])
            for f in r['blocks']:f['center'][1]+=q['width']*.5+(.40 if k==20 else -.02)-left
        if k==22:
            for f in r['blocks']:f['center'][0]=-10+q['length']*.5+4+f['size'][0]*.5
        items.append(r)
    def ignore(d,k):
        c=copy.deepcopy(d);c['control'].pop(k);return h(c)
    for j in range(4):
        assert len({ignore(items[i],'break_threshold_N')for i in [*range(j*4,j*4+4),16+j]})==1
        assert len({ignore(items[i],'initial_m_s')for i in range(j,16,4)})==1
    return items
def features(r,initial):
    # State at 0 and prescribed commands only. Integrate the driver alone, never simulator feedback.
    c=r['control'];q=r['spec'];b=r['blocks']
    mass=[v['mass']for v in b];cent=[v['center']for v in b];th=c['break_threshold_N']
    gap=min(v['center'][0]-v['size'][0]*.5 for v in b)-initial['pose'][0][0]-.5*q['length']
    side=min(v['center'][1]-v['size'][1]*.5 for v in b)-.5*q['width']
    geom=[(q['length']-3.8)*3,(q['width']-1.67)*5,(q['wheelbase']-2.3)*3,(q['mass']-940)*.004,(q['cargo']-78)*.02,
         (q['chest']-1.55)*5,(q['stroke']-.64)*5,(q['lid']-14.5)*.16,float(q['mount']=='rail'),(len(b)-7)*.5,
         (sum(mass)-100)*.02,np.mean([f['mass']/math.prod(f['size'])for f in b])/30.-1.,
         (b[0]['size'][0]-.78)*8,(b[0]['size'][1]-.73)*8,max(x[2]for x in cent)-1.4,np.std([x[1]for x in cent]),
         gap*.1,side,float(th is not None),0 if th is None else (th-355000)/150000.]
    v=initial['speed'];x=initial['pose'][0][0];seq=[]
    for i in range(144):
        u=sw=op=0;oldx=x;oldv=v
        for j in range(i*40,i*40+40):
            t=j/960.
            if c['start_brake_s']<=t<c['start_brake_s']+c['brake_time_s']:a=-5.35
            elif t>=c['stop_s']:a=-min(4.9,max(-2.,v*6.5))
            elif t>=c['accelerate_s']:a=2.35
            else:a=0.
            v+=a/960.;x+=v/960.;u+=a/40.
            sw+=int(c['unlatch_tick']is not None and j>=c['unlatch_tick'])/40.
            op+=(0 if j<c['actuator_tick']else 1.62 if t<2.37 else .88 if t<3.42 else .28)/40
        seq.append([oldv/5,oldx/10,v/5,x/10,u/5,sw,op,1/24,*geom])
    return np.asarray(seq,dtype='f4')
def targets(z):
    state=z['states'];names=z['names']
    event={r['kind']:r['tick']for r in z['events']}
    times=np.array([event.get(k,-1)for k in ('impact','fracture')],dtype='i4')
    assert times[1]<0 or 0<times[0]<=times[1]
    a=np.asarray([v['pose']for v in state]);wood=[i for i,name in enumerate(names)if name.startswith('wood')]
    assert a.shape[0]==145 and len(wood)>0 and [v['tick']for v in state]==list(range(0,5761,40))
    move=(a[:,wood,0]-a[0,wood,0]).mean(axis=1)
    y=np.asarray([[p['pose'][0][0],p['speed'],p['displacement'],p['angle'],move[i],int(0<times[0]<=i*40),int(p['broken'])]for i,p in enumerate(state)if i],dtype='f4')
    assert np.isfinite(y).all()and np.isfinite(a).all()
    return y,times,a.astype('f4')
def process(task):
    split,i,v=task;t=time.perf_counter();items=physical(v)
    xs=[];ys=[];st=[];pose=[];meta=[]
    for r in items:
        z=run(r)
        assert z['metrics']['finite']
        x=features(r,z['states'][0]);y,m,a=targets(z)
        xs.append(x);ys.append(y);st.append(m);pose.append(a)
        meta.append([z['metrics'][k]for k in ('peak_N','peak_depth_ratio','contact_sum_Ns','timing_s')])
    x=np.asarray(xs);assert np.isfinite(x).all()and x.shape==(23,144,28)
    for j in range(4):
        assert np.all(x[4*j:4*j+4,:,:-1]==x[4*j,:,:-1])
        assert np.all(x[j:16:4,:,8:]==x[j,:,8:])
    folder=Q/split;fname=folder/f'source-{i:04}.npz'
    with fname.open('xb')as f:
        np.savez(f,x=x,y=ys,tick=st,pose=pose,diag=meta,l0=json.dumps(items,ensure_ascii=False),names=json.dumps(z['names']))
    return dict(split=split,i=i,key=h(v),bytes=fname.stat().st_size,sha=sha(fname),cpu=sum(r[3]for r in meta),wall=time.perf_counter()-t)
def merge(split,rows):
    xx=[];yy=[];st=[];diag=[]
    for r in rows:
        p=Q/split/f"source-{r['i']:04}.npz"
        assert sha(p)==r['sha']
        with np.load(p,allow_pickle=False)as u:xx.append(u['x']);yy.append(u['y']);st.append(u['tick']);diag.append(u['diag'])
    x,y,stamp,fields=map(np.asarray,(xx,yy,st,diag))
    q=Q/(split+'.npz')
    with q.open('xb')as f:np.savez(f,x=x,y=y,tick=stamp,diag=fields)
    return dict(archive=q.name,sha=sha(q),count=len(x),total_bytes=q.stat().st_size+sum(k['bytes']for k in rows),sources=rows),y,stamp,fields
def regression():
    old=S.parent/'wm04-w1-20261224-a/p0-01/test'
    reg=read(W/'cases/design.json')['prev'];x=[];y=[];t=[]
    for v in sorted(reg,key=lambda z:z['tag']):
        loc=old/v['tag']
        assert sha(loc/'L0.json')==v['L0']and sha(loc/'L1.json')==v['L1']
        a=read(loc/'L0.json');b=read(loc/'L1.json');b['names']=a['names']
        x.append(features(a['world'],b['states'][0]));b0,t0,_=targets(b);y.append(b0);t.append(t0)
    q=Q/'reg.npz'
    with q.open('xb')as f:np.savez(f,x=np.array(x).reshape(3,2,144,-1),y=np.array(y).reshape(3,2,144,-1),tick=np.array(t).reshape(3,2,2))
    return sha(q)
def main():
    t=time.time()
    plan=read(W/'cases/design.json');assert sha(W/'src/dynamics.py')==plan['archive']
    tasks=[];results={};failed=[];log=W/'out'
    for split in SPLITS:
        grp=make(split);assert h(grp)==plan['splits'][split]['digest']
        (Q/split).mkdir()
        tasks.extend((split,i,v)for i,v in enumerate(grp))
    assert len(tasks)==1056
    put(log/'production-start.json',dict(at=t,n=len(tasks),seed=SPLITS))
    with ProcessPoolExecutor(88)as pool:
        fs={pool.submit(process,r):r[:2] for r in tasks}
        for i,f in enumerate(as_completed(fs),1):
            try:results[fs[f]]=f.result()
            except Exception as e:
                failed.append((fs[f],repr(e)));traceback.print_exc()
            if i%48==0 or i==len(tasks):print(i,len(failed),round(time.time()-t,2),flush=True)
    put(log/'failures.json',failed)
    assert not failed
    out={}
    for split,(n,_)in SPLITS.items():
        d,y,stamp,f=merge(split,[results[split,i]for i in range(n)])
        if split!='test':
            d['coverage']=coverage(y,stamp);d['over_depth']=int((f[:,:,1]>=.02).sum())
            if split=='fit':d['small']=coverage(y[:96],stamp[:96])
            print(split,d['coverage'])
        out[split]=d
    reg=regression()
    put(log/'production.json',dict(run=W.name,start=t,finish=time.time(),parts=out,reg=reg,code=sha(__file__)))
    print('SEALED',time.time()-t)
if __name__=='__main__':main()
