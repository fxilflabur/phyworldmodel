"""Restartable point-mass cup with torque-free pair forces and the frozen SE edge model.
Friction is external at the table. Internal and impactor contacts are central.
Units: spacing, one voxel mass, second. No hidden collision cache or rotational DOF.
"""
import os,sys,json,time,math,hashlib
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,os.environ["SE"])
from impact_models import ImpactQKVNet
from impact_data import extract_frame
D=torch.float64
def host(a):return a.detach().cpu().numpy().copy()
def dev(a,dtype=D):return torch.as_tensor(a,device='cuda',dtype=dtype).contiguous()
def read(p):return dict(np.load(p,allow_pickle=False))
def initial():
 a=read('data/double/wall/initial.npz')
 x=a["P0_m"];dx=float(a["s_m"]);i=a['src'];j=a['dst']
 v=np.zeros((len(x)+2,3));p=np.concatenate((x/dx,np.array([[-120,0,20.],[120,0,20.]])))
 rest=np.linalg.norm(p[i]-p[j],axis=-1)
 return dict(x=p,v=v,last=x.astype('f'),damage=np.zeros(len(i)),first=np.full(len(i),-1,dtype=np.int64),
             src=i,dst=j,rest=rest,scale=np.array(dx),step=np.array(0),touched=np.array([-1,-1],dtype=np.int64),impulse=np.zeros((2,3)),floor_sum=np.zeros(3),
             k=np.array(48000.),mass=np.array(376/374),radius=np.array(.03/dx),ball_mass=np.array(.5/(2400*dx**3)),gravity=np.array(9.81/dx),L=read('data/double/wall/track.npz')['L'])
class Sim:
 def __init__(self,state,count,sub=12):
  self.spec=state;self.sub=sub;self.b=count;self.n=len(state['x'])-2
  self.dx=float(state['scale']);self.G=float(state['gravity']);self.K=float(state['k'])
  self.h=1./(120*sub);self.tick=int(state['step']);self.off=self.tick
  self.src=dev(state['src'],torch.long);self.dst=dev(state['dst'],torch.long);self.rest=dev(state['rest'])
  self.m=float(state['mass']);self.mb=float(state['ball_mass']);self.radius=float(state['radius'])
  self.r=dev([.475]*self.n+[self.radius]*2);self.sumr=self.r[None,:]+self.r[:,None]
  self.inv=(1/dev([self.m]*self.n+[self.mb]*2))[None,:,None]
  self.mu=dev([.45]*self.n+[.30,.30])
  self.gravity=dev([0,0,-self.G])[None,None,:]
  graph=[[]for _ in range(self.n)]
  for k,(i,j) in enumerate(zip(state['src'],state['dst'])):graph[i].append((k,1));graph[j].append((k,-1))
  width=max(map(len,graph));idx=np.zeros((self.n,width),int);sign=idx.copy()
  for i,ls in enumerate(graph):
   for j,(q,s) in enumerate(ls):idx[i,j]=q;sign[i,j]=s
  self.idx=dev(idx,torch.long);self.sign=dev(sign)[None,:,:,None]
  self.dyn=['x','v','last','damage','first','touched','impulse','floor_sum']
  for k in self.dyn:
   tp=torch.int64 if k in ['first','touched'] else D
   setattr(self,k,dev(state[k],tp).unsqueeze(0).expand(count,*state[k].shape).clone())
  self.touch=torch.zeros(count,2,device='cuda',dtype=torch.bool)

  self.maxpen=torch.zeros(count,device='cuda',dtype=D)
  self.graph=None
 def snapshot(self,j):
  return {**self.spec,**{k:host(getattr(self,k)[j]) for k in self.dyn},'step':np.array(self.tick)}
 def insert(self,slot,actions):
  # Each incoming ball starts a short free flight. No imposed velocity after insertion.
  p=host(self.x[:,:self.n]);v=host(self.v[:,self.n+slot])
  positions=host(self.x[:,self.n+slot])
  L=self.spec['L'];dt=6/120.
  for j,(zone,speed) in enumerate(actions):
   if zone=='none':continue
   sign=1 if zone in ('wall','rim') else -1
   i=np.argmin(np.linalg.norm(L-np.array(dict(wall=(-4,0,5),rim=(-4,0,10),handle=(6,0,6),flank=(3,3,5))[zone]),axis=1))
   axis=1 if slot and zone in ['wall','rim'] else 0
   if axis:i=np.argmin(np.linalg.norm(L-np.array([0,-4,5 if zone=='wall' else 10]),axis=1))
   q=p[j,i].copy(); q[2]=max(q[2],self.radius+.5)
   rho=self.radius+.475
   lateral=np.linalg.norm(p[j][:,[1-axis,2]]-q[None,[1-axis,2]],axis=1)
   mask=lateral<rho
   lead=(p[j,mask,axis]*sign-np.sqrt(rho*rho-lateral[mask]**2)).min()
   positions[j]=q;positions[j,axis]=sign*(lead-speed*dt/self.dx)
   v[j]=[0.,0.,.5*self.G*dt];v[j,axis]=sign*speed/self.dx
   assert np.linalg.norm(p[j]-positions[j],axis=1).min()>rho
   # Abort rather than make the second ball start inside the first.
   if slot:assert np.linalg.norm(positions[j]-host(self.x[j,self.n]))>2*self.radius
  self.x[:,self.n+slot].copy_(dev(positions));self.v[:,self.n+slot].copy_(dev(v))
 def integrate(self):
  x=self.x;v=self.v;n=self.n;h=self.h
  # Each force is evaluated once and reduced over a fixed neighbor list.
  delta=x[:,self.dst]-x[:,self.src];r=torch.linalg.vector_norm(delta,dim=-1).clamp_min(1e-9)
  unit=delta/r[:,:,None]
  vel=((v[:,self.dst]-v[:,self.src])*unit).sum(-1)
  spring=(self.K*(1-.85*self.damage)*(r-self.rest)+35.*vel)*(self.first<0)
  edge=spring[:,:,None]*unit
  f0=(edge[:,self.idx]*self.sign).sum(2)
  # No separate orientation is assumed for spheres. Frictionless mutual contact.
  dist=torch.cdist(x,x,compute_mode="donot_use_mm_for_euclid_dist")
  pen=(self.sumr-dist)*(dist>1.e-8)
  self.maxpen.copy_(torch.maximum(self.maxpen,pen.amax((1,2))))
  self.touch.logical_or_((pen[:,-2:,:n]>0).any(-1))
  dv=(v*x).sum(-1)
  cross=torch.bmm(v,x.transpose(1,2))
  vr=(dv[:,:,None]+dv[:,None,:]-cross-cross.transpose(1,2))/dist.clamp_min(1e-8)
  rep=((pen*220000.-110.*vr).clamp_min(0)*(pen>0))/dist.clamp_min(1.e-8)
  contact=rep.sum(-1,keepdim=True)*x-torch.bmm(rep,x)
  self.impulse.add_(h*contact[:,n:])
  z=self.r-x[:,:,2];fz=(180000*z-125*v[:,:,2]).clamp_min(0)*(z>0)
  vv=v[:,:,:2]; speed=torch.linalg.vector_norm(vv,dim=2).clamp_min(1e-8)
  drag=torch.minimum(self.mu*fz/speed,1/(h*self.inv[0,:,0]))
  floor=torch.cat((-vv*drag[:,:,None],fz[:,:,None]),-1)
  self.floor_sum.add_(h*floor.sum(1))
  force=contact+floor; force[:,:n].add_(f0)
  v.add_(h*(self.gravity+force*self.inv)); x.add_(h*v)
 def makegraph(self):
  # Compile on discarded warm-up; restore ALL fields before physical time begins.
  fields=self.dyn+['touch','maxpen']
  backup=[getattr(self,k).clone()for k in fields]
  for _ in range(3):self.integrate()
  self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
   for _ in range(self.sub):self.integrate()
  for k,y in zip(fields,backup):getattr(self,k).copy_(y)
 def step(self):
  self.touch.zero_();self.graph.replay();self.tick+=1
  self.touched.copy_(torch.where(self.touch&(self.touched<0),self.tick,self.touched))
  l=torch.linalg.vector_norm(self.x[:,self.dst]-self.x[:,self.src],dim=-1)
  self.damage.add_(.48*(l/self.rest-1.-.08).clamp_min(0)*(self.first<0)).clamp_(0,1)
 def decide(self,model,slot):
  P=host(self.x[:,:self.n]*self.dx).astype('f');last=host(self.last).astype('f')
  live=host(self.first)<0;damage=host(self.damage).astype('f');imp=host(self.x[:,self.n+slot]*self.dx).astype('f')
  common={'src':self.spec['src'],'dst':self.spec['dst'],'rest':(self.spec['rest']*self.dx).astype('f'),
          'imp_r':.03,'d':dict(save_every=2,fps=120,family='brittle',crit_scale=1.,stiffness_scale=1.,strain_rate=.18,rate_sensitivity=0.),
          'b_crit':np.full(live.shape[1],.16,'f'),'b_stiff':np.ones(live.shape[1],'f')}
  rows=[]
  for i in range(self.b):
   a=dict(common,P=np.stack((last[i],P[i])),B=np.stack((~live[i],~live[i])),D=np.stack((damage[i],damage[i])),imp=np.stack((imp[i],imp[i])))
   rows.append(extract_frame(a,1)[:3])
  t=[dev(np.stack(z),torch.float32) for z in zip(*rows)]
  hazards,_=model(*t,ls=self.src,ld=self.dst)
  prob=1.-(1.-hazards[:,:,:2].sigmoid()).prod(-1)
  strain=(torch.linalg.vector_norm(self.x[:,self.dst]-self.x[:,self.src],dim=-1)/self.rest-1).abs()

  ok=(self.first<0)&(self.touched.ge(0).any(1)[:,None])&(strain>=.08)&(prob>=.40)
  cap=round(.03*len(self.src));top=torch.topk(torch.where(ok,prob,-1.),cap).values[:,-1:]
  hit=ok&(prob>=top)
  self.first.masked_fill_(hit,self.tick+1);self.damage.masked_fill_(hit,1.)
  self.last.copy_(dev(P))
 def sample(self):
  return dict(P=host(self.x[:,:self.n]*self.dx),v=host(self.v*self.dx),B=host(self.first>=0),D=host(self.damage),imp=host(self.x[:,-2]*self.dx),imp2=host(self.x[:,-1]*self.dx),impulse=host(self.impulse),ground=host(self.floor_sum))
def forward(m,model,end,fire):
 seq=[m.sample()];timer=time.perf_counter()
 if fire is not None:m.insert(int(m.tick>=64),fire)
 for st in range(m.tick,end,2):
  m.decide(model,int(st>=64));m.step();m.step()
  seq.append(m.sample())
 return {k:np.stack([r[k] for r in seq],axis=1) for k in seq[0]},time.perf_counter()-timer
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run(task,path,sub=12):
 torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
 q=torch.load(os.environ['CK'],map_location='cpu',weights_only=True);model=ImpactQKVNet(q['config']['H'],96,True,18)
 model.load_state_dict(q['state_dict']);model.to('cuda').eval()
 root=Path('data')/task;root.mkdir()
 p=Path(path);opts=json.loads(p.read_text());acts=opts['actions'];n=len(acts)
 t0=time.perf_counter();first=None
 if 'resume' in opts:
  f=Path(opts['resume']);assert digest(f)==opts['digest']
  m=Sim(read(f),n,sub);m.makegraph()
 else:
  m=Sim(initial(),len(opts['pre']),sub);m.makegraph()
  first,td=forward(m,model,64,opts['pre'])
  np.savez_compressed(root/'first.npz',**first)
  for j in range(m.b):
   snap=m.snapshot(j);np.savez_compressed(root/f'S1_{j}.npz',**snap)
  print('FIRST',host(m.touched).tolist(),host((m.first>=0).sum(1)).tolist(),host(((m.first<0)*m.damage).sum(1)).round(5),flush=True)
  if m.b!=n:
   assert m.b==1
   # In-memory copy of dynamic tensors, no storage reads or prefix repetition.
   nxt=Sim(initial(),n,sub)
   for k in m.dyn:getattr(nxt,k).copy_(getattr(m,k).expand_as(getattr(nxt,k)))
   nxt.tick=m.tick;nxt.makegraph();m=nxt
 base=m.sample()
 if opts.get('equal'):assert all(np.array_equal(v,np.broadcast_to(v[0],v.shape)) for v in base.values())
 if opts.get('wipe'):m.damage.masked_fill_(m.first<0,0.)
 if opts.get('control')=='forget':m.last.copy_(m.x[:,:m.n]*m.dx)
 if opts.get('stop'):return
 after,dt=forward(m,model,174,acts)
 np.savez_compressed(root/'after.npz',**after,src=m.spec['src'],dst=m.spec['dst'],L=m.spec['L'],first=host(m.first),touch=host(m.touched))
 report=dict(task=task,sub=sub,batch=n,total_s=time.perf_counter()-t0,after_s=dt,throughput=n/dt,
  peak_MiB=torch.cuda.max_memory_allocated()/2**20,contacts=host(m.touched).tolist(),broken=host((m.first>=0).sum(1)).tolist(),pen=host(m.maxpen).tolist(),state=opts.get('digest'),opts=opts)
 (root/'report.json').write_text(json.dumps(report))
 print(json.dumps(report),flush=True)
if __name__=='__main__':
 with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):run(*sys.argv[1:3],int(sys.argv[3])if len(sys.argv)>3 else 12)
