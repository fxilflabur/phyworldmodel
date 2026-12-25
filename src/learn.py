"""A single reserved job, trained on fit and scored on dev only. No holdout or simulator dependency."""
import os,sys,time,math,json,hashlib,io,datetime,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from design import job,alljobs,SEEDS,STEPS,BATCH,ROWS,WIDTHS,SIZES,ARMS
from briefs import put,read,sha
W=Path(os.environ['W']);S=Path(os.environ['S']);A=W/'out';Q=S/'corpus'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def parse(tag):
    a,n,w,s=tag.split('-');assert tag in alljobs()
    return a,int(n[1:]),int(w[1:]),int(s)
def load_array(name,digest):
    f=Q/(name+'.npz')
    with f.open('rb')as fd:
        m=hashlib.sha256()
        for chunk in iter(lambda:fd.read(2**22),b''):m.update(chunk)
        assert m.hexdigest()==digest
        fd.seek(0)
        with np.load(fd,allow_pickle=False)as z:return tuple(z[k] for k in ('x','y','tick','diag') if k in z)
def frozen_inputs(x,arm,seed):
    if arm!='S':return x
    # Same seeded, within-load strength permutation across sizes at test time, geometry and rigid rows untouched.
    n=len(x);assert x.shape[1]==23
    rng=np.random.default_rng(seed)
    a=x.copy();v=x[:,:16,0,-1].reshape(n,4,4)
    inds=rng.random(v.shape).argsort(-1)
    a[:,:16,:,-1]=np.take_along_axis(v,inds,axis=-1).reshape(n,16,1)
    assert np.array_equal(a[...,:-1],x[...,:-1])
    return a
class GRU(nn.Module):
    def __init__(self,width,arm):
        super().__init__();self.arm=arm
        self.enc=nn.GRU(28,width,batch_first=True)
        self.head=nn.Linear(width,6)
    def forward(self,x):
        f=x if self.arm!='C' else F.pad(x[:,:,:8],(0,20))
        z,_=self.enc(f)
        a=self.head(z)
        dt=x[:,:,7]
        dv=a[:,:,0]
        return torch.stack((x[:,:,3]*10+torch.cumsum(dt*dv,1),x[:,:,2]*5+dv,.32*a[:,:,1],1.25*a[:,:,2],
            torch.cumsum(dt*3.*a[:,:,3],1),a[:,:,4],a[:,:,5]),-1)
def objective(z,y,units):
    pos=F.smooth_l1_loss(z[:,:,:5]/units,y[:,:,:5]/units,reduction='none').sum(-1).mean()
    evt=F.binary_cross_entropy_with_logits(z[:,:,5:],y[:,:,5:],reduction='none')
    return pos+evt[:,:,0].mean()+2.*evt[:,:,1].mean()+evt[:,-1,1].mean()
@torch.no_grad()
def check(net,x,y,step):
    net.eval()
    pred=torch.cat([net(b)for b in x.split(256)],dim=0)
    assert torch.isfinite(pred).all()
    main=torch.arange(len(x),device=x.device)%23<16
    prob=pred[main,-1,6].sigmoid();truth=y[main,-1,6]
    err=pred-y
    b=dict(step=step,brier=float((prob-truth).square().mean()),accuracy=float(((prob>=.5)==(truth>=.5)).float().mean()),
       speed=float(err[:,:,1].abs().mean()),lid=float(err[:,:,3].abs().mean()*180/math.pi),rail_mm=float(err[:,:,2].abs().mean()*1000))
    net.train();return b
def digest(net):
    return hashlib.sha256(b''.join(q.detach().cpu().numpy().tobytes()for q in net.parameters())).hexdigest()
def train(tag):
    assert torch.cuda.device_count()==1 and '5090' in torch.cuda.get_device_name() and os.environ.get('WM04_SLOT')!=None
    start=time.monotonic();arm,n,width,seed=parse(tag);code=sha(__file__)
    assert code==read(A/'train-freeze.json')['files']['src/learn.py']
    result=A/'runs'/tag;result.mkdir()
    torch.manual_seed(seed);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    d=read(A/'allowed.json')
    assert sorted(d)==['dev','fit']
    x,y,*_=load_array('fit',d['fit'])
    v,t,*_=load_array('dev',d['dev'])
    assert x.shape==(768,23,144,28) and v.shape==(96,23,144,28)
    def tensor(z):return torch.as_tensor(z.reshape(-1,144,z.shape[-1]),dtype=torch.float32,device='cuda')
    tx,ty=tensor(x[:n]),tensor(y[:n])
    val=tensor(frozen_inputs(v,arm,seed+50000));val_y=tensor(t)
    assert tx.shape[0]==n*23 and torch.isfinite(tx).all() and torch.isfinite(ty).all()
    net=GRU(width,arm).cuda()
    initial=digest(net);pcount=sum(p.numel()for p in net.parameters())
    before=[p.detach().clone()for p in net.parameters()]
    # Batches share the same stream at each data size, independently of device assignment.
    batch=np.random.default_rng(seed).integers(0,n*23,size=(STEPS,BATCH),dtype='int32')
    ids_hash=hashlib.sha256(batch.tobytes()).hexdigest()
    ix=torch.as_tensor(batch,device='cuda',dtype=torch.int64)
    perm=torch.Generator(device='cuda').manual_seed(320000+seed)
    strengths=tx[:,0,-1].contiguous()
    rec=dict(job=tag,n=n,arm=arm,width=width,params=pcount,seed=seed,code=code,initial=initial,sampling=ids_hash,
             unique=int(len(np.unique(batch))),exposures=int(batch.size),started=now(),slot=int(os.environ['WM04_SLOT']),gpu=torch.cuda.get_device_name(),
             torch=torch.__version__,batch=BATCH,nominal_steps=STEPS,units='SI, rad',tf32=False)
    put(result/'start.json',rec)
    lr0=.003*math.sqrt(96/width)
    opt=torch.optim.AdamW(net.parameters(),lr=lr0,weight_decay=.01,fused=True)
    units=torch.tensor([.40,.50,.13,.45,.60],device='cuda')
    torch.cuda.synchronize();boot=time.monotonic();history=[];dev=[];prev=boot
    train_s=0.;dev_s=0.;peak=0.;times=[];time64=None
    with (result/'curve.jsonl').open('x')as output:
        for step in range(1,STEPS+1):
            ids=ix[step-1];inp=tx[ids]
            if arm=='S':
                # Each block's permutation is random per update, not a learnable fixed remapping.
                col=ids%23;skip=col>=16
                pool=ids//23*4+col.clamp_max(15)//4
                pi=torch.rand((n*4,4),device='cuda',generator=perm).argsort(-1)
                replace=ids-(col%4)+pi[pool,col%4]
                inp[:,:,-1]=strengths[torch.where(skip,ids,replace)][:,None]
            rate=lr0*(.08+.92*(1+math.cos(math.pi*(step-1)/(STEPS-1)))/2)
            opt.param_groups[0]['lr']=rate;opt.zero_grad(set_to_none=True)
            loss=objective(net(inp),ty[ids],units)
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            g=float(norm);l=float(loss)
            if not math.isfinite(l+g)or g>=1000:
                torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),ids=ids,step=step),S/'models'/(tag+'-failed.pt'))
                put(result/'failure.json',dict(step=step,reason='pre-update guard',grad=str(g),loss=str(l),at=now()));raise FloatingPointError(step)
            opt.step();peak=max(peak,g)
            row=[step,l,g,rate];history.append(row);output.write(json.dumps(row)+'\n')
            if step==1:
                change=max(float((p.detach()-p0).abs().max()) for p,p0 in zip(net.parameters(),before))
                assert change>0 and math.isfinite(change)
                first=dict(step=1,time=now(),wall=time.monotonic()-boot,max_change=change,loss=l,gradient=g,params=pcount,gpu=rec['slot'])
                put(result/'first.json',first);print('FIRST',tag,first,flush=True)
            if step%64==0:
                torch.cuda.synchronize();wall=time.monotonic()-prev;times.append(wall)
                if step==64:time64=wall
                train_s+=wall;output.flush()
                if step in (128,512,1024,2048,3072):
                    t0=time.monotonic();ev=check(net,val,val_y,step)
                    torch.cuda.synchronize();dev_s+=time.monotonic()-t0;dev.append(ev)
                    put(result/f'dev{step}.json',ev)
                    print('DEV',tag,ev,'elapsed',round(time.monotonic()-start,3),flush=True)
                prev=time.monotonic()
    assert all(torch.isfinite(p).all()for p in net.parameters())
    path=S/'models'/(tag+'.pt')
    with path.open('xb')as fd:torch.save(net.state_dict(),fd)
    end=dict(**rec,time=now(),steps=step,dev=dev,sha=sha(path),parameters=digest(net),first=first,peak_norm=peak,peak_allocated=torch.cuda.max_memory_allocated(),
      steady_s=train_s-time64,steady_steps=STEPS-64,train_s=train_s,dev_s=dev_s,seconds=time.monotonic()-start,
      runs64=times,curve=sha(result/'curve.jsonl'),clip=sum(q[2]>1 for q in history),loss_last64=float(np.mean([q[1]for q in history[-64:]])))
    put(result/'complete.json',end)
    print('DONE',tag,step,end['seconds'],end['peak_allocated'])
if __name__=='__main__':train(sys.argv[1])
