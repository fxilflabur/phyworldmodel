"""Same-topology QKV batching over independent Blender Bullet workers."""
import sys,os,time,json,subprocess as sp,hashlib,math,contextlib
from pathlib import Path as P
import numpy as np, torch
from bullet_adapter import build
sys.path.insert(0,os.environ['SE'])
from run_full_model_pipeline import BL,send_msg,recv_msg,ImpactQKVNet,extract_frame,make_lattice
def frames(s):
 keys=['P','B','D','imp']
 return tuple(s[k] for k in keys)
def line(x,v,at=14,extra=5):
 return dict(center=list(map(float,x)),velocity=list(map(float,v)),at=at,release=at+extra)
def controls(meta,q,spec):
 zone,speed,at,extra=spec
 side=1 if zone in ['rim','wall','low'] else -1
 target=dict(rim=(0,0,10),wall=(0,0,5),handle=(6,0,5),flank=(0,3,5),low=(0,0,3),none=(0,0,5))[zone]
 if zone=='none':return line([-.7,0,.18],[0.,0.,0.],at,10000)
 x=np.array(meta['origin'])+np.array(target)*meta['dx']
 dx=meta["dx"]
 # Aim using the geometry at the decision time; use the nearest prior exposed surface.
 transverse=np.linalg.norm(np.maximum(np.abs(q[:,1:]-x[None,1:])-.475*dx,0),axis=1)
 active=transverse<.03
 if not active.any():raise ValueError('no planned target')
 u=q[active,0]*side-.475*dx-np.sqrt(.03**2-transverse[active]**2)
 x[0]=side*u.min()
 return line(x,[speed*side,0.,0.],at,extra)
def invoke(label,jobs):
 tic=time.perf_counter
 t0=tic()
 out=P('data')/label;out.mkdir(exist_ok=False)
 build(out/'worker.py')
 cold=jobs[0].get('cold')
 h=dict(np.load(cold,allow_pickle=False)) if cold else None
 base=dict(np.load('data/se/e2e_init_input.npz',allow_pickle=False)) if not cold else {k:v for k,v in h.items() if k not in ('P','q','B','D','imp','velocity','first','firstTouch','rest','index')}
 x=base['P0_m'];dx=float(base['s_m']);L,_=make_lattice('mug')
 if cold:
  ids=np.sort(np.unique(L,axis=0,return_index=True)[1]);L=L[ids]
 if not cold and jobs[0].get('ground'):
  x=x.copy();x[:,2]+=.475*dx-x[:,2].min();base['P0_m']=x
 origin=(x-L*dx).mean(0);assert np.max(abs(x-(L*dx+origin)))<1e-5
 n=jobs[0].get('steps',110);assert all(j.get('steps',110)==n and j.get('unique',False)==jobs[0].get('unique',False) for j in jobs)
 if not cold and jobs[0].get('unique'):
  ids=np.sort(np.unique(L,axis=0,return_index=True)[1]);L=L[ids];x=x[ids]
  i,j=np.where(np.triu(np.sum((L[:,None]-L[None,:])**2,axis=-1)<=3,1))
  base.update(P0_m=x,src=i,dst=j,b_crit=np.full(len(i),.16,np.float32),b_stiff=np.ones(len(i),np.float32))
 src,dst=base['src'],base['dst']
 rest=np.linalg.norm(x[dst]-x[src],axis=1).astype('f')
 common=dict(src=src,dst=dst,rest=rest,b_crit=base['b_crit'],b_stiff=base['b_stiff'],imp_r=.03,d=dict(family="brittle",crit_scale=1.,stiffness_scale=1.,strain_rate=.18,rate_sensitivity=0.,save_every=2,fps=120))
 dev='cuda:0';ck=torch.load(os.environ['CK'],map_location='cpu',weights_only=True)
 model=ImpactQKVNet(ck['config']['H'],96,True,18);model.load_state_dict(ck['state_dict']);model.to(dev).eval()
 ls=torch.as_tensor(src,device=dev);ld=torch.as_tensor(dst,device=dev)
 stages={};records={};meta=dict(origin=origin.tolist(),dx=dx)
 with contextlib.ExitStack() as stack:
  workers=[]
  for j in jobs:
   fn=out/j['id'];fn.mkdir()
   inp=dict(base,steps_total=n,k_bond0=j.get('stiff',12000.))
   cfg=dict(cold=str(P(cold).resolve()) if cold else None,init_npz=str((fn/'initial.npz').resolve()),mass=j.get('mass',1),double='second' in j,branch=j.get('branch',0))
   if 'first' in j:
    cfg['first']=controls(meta,x,j['first'])
    cfg['first']['center'][2]+=dx*j.get('dz',0)
    inp['guide_steps']=cfg['first']['release']
   if 'release' in j:inp['guide_steps']=j['release']
   # Future action geometry is loaded only after touching the decision boundary.
   if cfg["double"]:cfg['second']=j['second']
   np.savez_compressed(fn/'initial.npz',**inp)
   (fn/'control.json').write_text(json.dumps(cfg))
   err=stack.enter_context(open(fn/'bl.log','wb'))
   proc=sp.Popen([BL,'-b','-t','3','--factory-startup','--python',str((out/'worker.py').resolve()),'--','--cfg',str((fn/'control.json').resolve())],stdin=sp.PIPE,stdout=sp.PIPE,stderr=err)
   def close(p):
    if p.poll() is None:p.terminate();p.wait(timeout=20)
   stack.callback(close,proc);workers.append(proc)
  states=[[recv_msg(w.stdout)] for w in workers];events=[[] for w in workers]
  batch=len(jobs); gpu_ms=[];wait=[];ft=[]; select=[];tic0=tic()
  phase=int(h['index']) if cold else 0
  assert all(seq[0]['step']==phase for seq in states)
  for step in range(phase,n,2):
   pre=tic();features=[]
   for r,(seq,j) in enumerate(zip(states,jobs)):
    def impact(v):return v['imp2'] if j.get('second') and v['step']>=j['branch'] else v['imp']
    yy=seq[-2:]
    if cold and step==phase:
     prev={k:h[k][0] for k in ['P','B','D','imp']}
     prev['step']=step-2;yy=[prev,seq[-1]]
    sd=dict(common,P=np.stack([v['P'] for v in yy]),B=np.stack([v['B']for v in yy]),D=np.stack([v['D']for v in yy]),imp=np.stack([impact(v) for v in yy]))
    if j.get('wipe') and step==j['branch']:sd['D'][-1,~sd['B'][-1]]=0
    features.append(extract_frame(sd,len(yy)-1,horiz=8)[:3])
   ts=[torch.as_tensor(np.stack(z),device=dev) for z in zip(*features)]
   start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
   ft.append(tic()-pre);start.record()
   with torch.inference_mode():
    logits,_=model(*ts,ls=ls,ld=ld);raw=torch.sigmoid(logits[:,:,:2])
   end.record();probs=raw.cpu().numpy();gpu_ms.append(start.elapsed_time(end));post=tic()
   for worker,j,seq,ev,p in zip(workers,jobs,states,events,probs):
    y=seq[-1]; score=1.-np.prod(1.-np.clip(p,0,1),axis=1);st=np.linalg.norm(y['P'][src]-y['P'][dst],axis=1)/rest-1.
    cand=(~y['B'])&(score>=j.get('thr',.40));proposed=int(cand.sum());guard=j.get('guard',False)
    if guard:
     cand &= (abs(st)>=j.get('strain',.025))|(y['D']>.005)
     if not any(y['touch']):cand[:]=False
     if j.get('local_only'):cand &= (np.abs(st)>=j.get('strain',.08))
    if j.get('rule'):cand=(~y['B']) & ((st>.16)|(st<-.256)|(y['D']>=1))
    take=np.flatnonzero(cand);cap=max(1,round(len(src)*j.get('cap',.03)))
    if len(take)>cap and not j.get('rule'):take=take[np.argsort(-score[take])[:cap]]
    ev.append([step,proposed,int(cand.sum()),len(take),float(np.max(np.abs(st[~y['B']]),initial=0))])
    send_msg(worker.stdin,{"op":"advance","breaks":take.tolist(),"wipe":bool(j.get('wipe') and step==j.get('branch'))})
   select.append(tic()-post);ts0=tic()
   for w,seq in zip(workers,states):seq.append(recv_msg(w.stdout))
   wait.append(tic()-ts0)
  total=tic()-tic0
  assert all(seq[-1]['step']==n for seq in states)
  for w in workers:assert recv_msg(w.stdout)['bye'];assert w.wait(timeout=15)==0
  for j,seq,ev in zip(jobs,states,events):
   p=out/j['id'];q={k:np.asarray([v[k] for v in seq]) for k in ['P','B','D','q','imp','imp2']}
   np.savez_compressed(p/'track.npz',**q,src=src,dst=dst,L=L,events=ev)
   assert np.isfinite(q['P']).all() and (np.diff(q['B'].astype(int),axis=0)>=0).all()
   info=dict(job=j,touch=seq[-1]['touch'],broken=q['B'].sum(1).tolist(),damage=np.where(~q['B'],q['D'],0).sum(1).tolist(),center=q['P'].mean(1).tolist())
   records[j['id']]=info
   (p/'summary.json').write_text(json.dumps(info));print(j['id'],info['touch'],info['broken'][-1],round(info['damage'][-1],3),flush=True)
 metrics=dict(total=tic()-t0,integration=total,case_s=batch/total,batch=batch,torchMiB=torch.cuda.max_memory_allocated()/2**20,model_ms=gpu_ms,prepare=ft,decide=select,physics_io=wait)
 (out/'run.json').write_text(json.dumps(dict(meta=meta,metrics=metrics,outputs=records)))
 print('finished',batch,metrics['total'],flush=True)
if __name__=='__main__':invoke(sys.argv[1],json.loads(P(sys.argv[2]).read_text()))
