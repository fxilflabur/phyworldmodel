"""Explore post-impact updates to multiple persistent hypotheses using only current images."""
import torch
from common import solid,estimate,numpy
from memory22 import clone_state,sequential,restore,suffix,drive
from local15 import LocalBasis
from rig13 import raster
from scenes import prepare,oracle,key,image_seed
from run22 import scores

NAMES=("joint","original","fewer","more")
TIME=(44,56,68,80)


def alternatives(old,new):
    return (new,old,dict(new,absent=new["prob"]>=.65),dict(new,absent=new["prob"]>=.28))


def likelihood(m,rig,positions,images):
    """A robust optical misfit. Only compare markers readable in all hypotheses at the same time."""
    prior=positions[0][0].new_tensor([.55,.15,.15,.15])
    count=len(positions)
    b=len(positions[0][0])
    weights=[]
    valid=[]
    cumulative=torch.zeros(b,count,device=m.device)
    for j,frame in enumerate(images):
        if frame.step!=TIME[j]:
            raise ValueError("Out-of-order observation")
        innovations=[]
        visible=[]
        for path in positions:
            x=path[j]
            synth=raster(rig,x,frame.step)
            q,w,f,_=rig.read(x,frame)
            r,h,g,_=rig.read(x,synth)
            n=len(m.faces)
            innovations.append((q-r)[:,:,:n])
            visible.append((w*h*((f-g).abs()<1.2))[:,:,:n])
        common=torch.stack(visible,1).amin(1)
        rays=common.sum((1,2))
        error=torch.stack(innovations,1).square().sum(-1)
        loglik=(torch.log1p(error/(.015**2))*common[:,None]).sum((2,3))/rays.clamp_min(1.)[:,None]
        effective=(rays/8.).clamp_max(24.)
        cumulative=cumulative-.5*effective[:,None]*loglik
        weights.append((prior.log()[None]+cumulative).softmax(1))
        valid.append(rays)
    return torch.stack(weights,1),torch.stack(valid,1)


def select(branches,iw):
    return {k:torch.stack([y[k] for y in branches],1)[torch.arange(len(iw),device=iw.device),iw]
            for k in ("x","v","first","impulse","energy")}


def experiment(app,panel,split,start,n):
    m,rig,_,p,d,survey=prepare(app,split,"ensemble",panel,start,n)
    identity=key(split,"ensemble",panel)
    old,new=estimate(app,m,rig,p,survey)
    net=solid(app)
    ref=sequential(m,p,oracle(d),None)
    images=[raster(rig,ref.frames[t][0],t,image_seed(identity,start,673+j),panel=="joint",2) for j,t in enumerate(TIME)]
    hypotheses=alternatives(old,new)
    worlds=[sequential(m,p,z,net) for z in hypotheses]
    trajectories=[[w.frames[t][0] for t in TIME] for w in worlds]
    posterior,rays=likelihood(m,rig,trajectories,images)
    # Develop the selection on images received before the public actuation, then close the sensor.
    iw=posterior[:,-1].argmax(1)
    initial=posterior.new_tensor([.55,.15,.15,.15]).expand(len(iw),-1)
    if not start:
        from rig13 import ImageSet
        none=[ImageSet(im.step,torch.zeros_like(im.rgb),torch.zeros_like(im.z)) for im in images]
        blank,observed=likelihood(m,rig,trajectories,none)
        assert not observed.any() and torch.allclose(blank,initial[:,None],atol=1.e-6)
        alt=likelihood(m,rig,trajectories,images[:2]+none[2:])[0]
        assert torch.equal(alt[:,:2],posterior[:,:2])
    branches=[suffix(m,restore(m,p,z,net,clone_state(w),False),drive(m,p)) for w,z in zip(worlds,hypotheses)]
    chosen=select(branches,iw)
    gt=suffix(m,ref,drive(m,p))
    q=dict(selected=iw,top=posterior[:,-1].amax(1),rays=rays.mean(1),entropy=-(posterior[:,-1]*posterior[:,-1].clamp_min(1.e-14).log()).sum(1))
    for k,v in zip((*NAMES,"map"),(*branches,chosen)):
        q.update({k+"_"+s:z for s,z in scores(m,v,gt).items()})
    loc=torch.stack([z["x"][:,:,:m.bound] for z in branches],1)
    hard=torch.stack([z["first"][:,m.b<m.bound]<=160 for z in branches],1).float()
    for k,wt in (("fixed",initial),("optical",posterior[:,-1])):
        expected=(loc*wt[:,:,None,None,None]).sum(1)
        q[k+"_mean"]=(expected-gt["x"][:,:,:m.bound]).norm(dim=-1).mean((1,2))
        prob=(wt[:,:,None]*hard).sum(1)
        q[k+"_brier"]=((gt["first"][:,m.b<m.bound]<=160).float()-prob).square().mean(1)
        q[k+"_mass"]=wt[:,0]
    q["oracle_best"]=torch.stack([q[k+"_position"] for k in NAMES],1).amin(1)
    res=max(float(y["residual"].max()) for y in [gt,*branches])
    return {k:numpy(v) for k,v in q.items()},dict(paths=5,residual=res)
