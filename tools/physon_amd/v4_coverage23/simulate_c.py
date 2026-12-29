"""Original FT10 motion on the anchored plate, with controlled replacement of material properties."""
import torch,numpy as np
from materials_c import network
from common import ROOT,solid,numpy,load
from glass22 import Glass,capture,METRICS,START
from bodies10 import truth_table,gather

FACTORS=("stiffness","threshold","viscosity","contact","history")


def construct(app,src,mat,h,damage,model,switches):
    # The 203-link topology comes from the single published world, used here as a fixed input.
    reference=load(ROOT/"records/unload_long/glass1.npz")
    damage_mask=reference["live"][0].copy()
    damage_mask[src["b"]>=245]=True
    assert (~damage_mask).sum()==203
    b=len(mat)
    w=Glass(app,src,tuple(["gravity"]*b))
    m=w.m
    assert len(h)==len(damage)==len(switches)==b
    w.net=model
    w.x.copy_(w.anchor)
    w.v.zero_()
    height=torch.as_tensor(h,device=m.device)
    w.x[:,245:,2]+=(height-w.x[:,245:,2].mean(1))[:,None]
    d=torch.as_tensor(damage,device=m.device,dtype=torch.bool)
    w.live.copy_(torch.where(d[:,None],torch.as_tensor(damage_mask,device=m.device),True))
    w.first.copy_((~w.live).double())
    # Structural pairs use the declared core; original contact lookup uses the public outer class 0.
    table=torch.as_tensor(mat,device=m.device)
    masks=torch.as_tensor(switches,device=m.device)
    net_table=model.encode(table)
    ref_table=truth_table(table)
    flag=lambda i:((masks>>i)&1).bool()
    use=torch.stack((flag(0),flag(1),flag(3),flag(3),flag(2)),1)
    data=torch.where(use[:,None],ref_table,net_table)
    pair=(m.mask[m.a].long()+m.mask[m.b].long())[None].expand(b,-1)
    w.mat=gather(data,pair)
    w.refmat=w.mat
    w.flags["reference"]=flag(4)[:,None]
    w.spring=data[:,0,2:3].expand(-1,m.nc).contiguous()
    w.damper=data[:,0,3:4].expand(-1,m.nc).contiguous()
    x=w.public(m,w.x,w.v,w.live)[0]
    w.history.copy_(x[:,:,None].expand(-1,-1,4,-1))
    k=model.response(w.mat,w.history.float())[0]
    w.last_k.copy_(torch.where(w.flags["reference"],w.reference(w.refmat,w.history)[0],k.double()))
    return w,data,ref_table


def run(app,src,params,model,steps,keep=True):
    w,material,target=construct(app,src,*params[:3],model,params[3])
    old=w.live.clone()
    graph,out=capture(w)
    log=[]
    trace=[]
    for i in range(steps):
        graph.replay()
        log.append(out.clone())
        if keep and i%4==3:
            trace.append(w.x[:,:245].float().clone())
    q=torch.stack(log,1)
    region=w.m.b<245
    new=(old&~w.live)&region
    outer=(~w.m.mask[w.m.a])&(~w.m.mask[w.m.b])
    assert not ((~old)&w.live).any() and q.isfinite().all()
    assert not q[:,:,[METRICS.index(k) for k in ("invalid","dead_force","anchor_shift")]].any()
    assert float(q[:,:,METRICS.index("peak_power_defect")].max())<1.e-8
    active=q[:,:,METRICS.index("contact")]>0
    assert active.any(1).all()
    first=torch.where(new,w.first-START,0.)[:,region].round().int()
    assert torch.equal(first.gt(0).sum(1),new.sum(1))
    values=dict(new=new.sum(1),exterior=(new&outer).sum(1),first=first,hit=active.long().argmax(1)+1,
        impulse=q[:,:,METRICS.index("contact")].sum(1),mare=((material-target).abs()/target).mean(1))
    if keep:
        values["x"]=torch.stack(trace,1)
    return values


def paired(app,src,pairs,heights,model,oracle=False,steps=420):
    b=len(pairs)
    mat=np.repeat(pairs,2,axis=0)
    h=np.repeat(heights,2)
    mask=np.tile(np.array([False,True]),b)
    switches=np.full(b*2,31 if oracle else 0,np.int64)
    return run(app,src,(mat,h,mask,switches),model,steps)


def factor_grid(app,src):
    cases=32
    n=cases*4
    mat=np.repeat(src["materials"],n,0)
    h=np.tile(np.repeat([float(src["x"][0,245:,2].mean()),5.5],2),cases)
    old=np.tile([False,True],2*cases)
    stops=np.repeat(np.arange(cases),4)
    d=run(app,src,(mat,h,old,stops),solid(app),600,False)
    return {k:numpy(v).reshape(32,2,2) for k,v in d.items() if k in ("new","exterior","impulse","hit")}


def measure(y,ref):
    a,b=y["first"],ref["first"]
    tp=(a>0)&(b>0)
    d=(y["x"]-ref["x"]).norm(dim=-1)
    metrics=dict(position=d.mean((1,2)),last=d[:,-1].mean(1),new=y["new"],truth=ref["new"],
        outside=y["exterior"],ref_outside=ref["exterior"],count_error=(y["new"]-ref["new"]).abs(),
        outer_error=(y["exterior"]-ref["exterior"]).abs(),pair_match=tp.sum(1),
        timed=(tp&((a-b).abs()<=4)).sum(1),impulse=(y["impulse"]-ref["impulse"]).abs())
    for i,name in enumerate(("modulus","critical","spring","damper","viscosity")):
        metrics[name]=y["mare"][:,i]
    return {k:numpy(v).reshape(-1,2) for k,v in metrics.items()}
