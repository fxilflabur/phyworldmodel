"""Physical branch table generation for independent scoring. Opaque labels are joined only in audit()."""
import torch
from trial import now,W,S,SEEDS,RECORD,LINE,read,digest,locked
from branches import PRIMARY,UNSEEN,KEYS,SECOND,share,response,camera_feedback
from apparatus import specimen_group
from world import runtime,frozen,domain,energy,fork,start,missing,exchange,encode,packed,restore,state_bytes,equal,commit
from evidence import prestate,observe_after,BATCH

JOINT=LINE=="j"


def file(split,idx):
    return S/"cache"/f"shard_{split}_{idx}.pt"


def exposure(rig,actual,split,offset):
    from rig13 import raster,ImageSet
    from trial import PREFIX,SPLIT
    packets=[]
    for i in range(actual.size(1)):
        # Reuse the optical noise within a family across alternative actions.
        pic=raster(rig,actual[:,i].contiguous(),80,PREFIX+SPLIT[split]+offset+678100001,
                   split in ("noise","both","jointdev"),2)
        if split=="blank":pic=ImageSet(80,torch.zeros_like(pic.rgb),torch.zeros_like(pic.z))
        packets.append(pic)
    return packets


def summarize(m,p,z,weight,root,view,reading):
    # The planner cannot use the hidden geometry, reference velocities or target reactions.
    g=torch.stack((z["material"].mean(1),z["material"].std(1),z["sd"].mean(1),z["prob"].mean(1),
                   z["absent"].float().mean(1),z["uncertain"].mean(1),weight),1)
    features=torch.cat([g,p["materials"].flatten(1),m.eta[None].expand(len(g),-1)*.2,
                        root,view],1)
    return dict(scene=features,reading=reading)


def foresight(m,rig,p,z,w,keys,group,images):
    root=response(w,p)
    kept=[q.clone() for q in (w.x,w.v,w.live,w.first,w.work,w.neighbors)]
    path=share(w,p,keys,group)
    assert all(torch.equal(q,s) for q,s in zip(kept,(w.x,w.v,w.live,w.first,w.work,w.neighbors)))
    # Exposures are evaluated independently and condition only continuations of that first action.
    feedback=torch.stack([camera_feedback(m,rig,p,None,path["signal"][:,i].contiguous(),packet)
                          for i,packet in enumerate(images)],1)
    features=summarize(m,p,z,root[:,10],root[:,:13],root[:,14:],feedback)
    return dict(**features,y=path["y"],pre=path["pre"]),path


def audit(m,pred,truth,reference,z):
    b=m.bound
    y=pred["y"];r=reference["y"]
    # End positions, velocity, surviving structure and irreversible changes are never evaluated by the model.
    xerr=(pred["x"][:,:,:b]-reference["x"][:,:,:b]).norm(dim=-1).mean(-1)
    verr=(pred["v"][:,:,:b]-reference["v"][:,:,:b]).norm(dim=-1).mean(-1)
    keep=m.a<b
    a,c=pred["first"][:,:,keep],reference["first"][:,:,keep]
    hit=a<=160;actual=c<=160
    pnew=(a>0)&hit;tnew=(c>0)&actual
    present=(~hit).float()
    support=(~actual).float()
    # Only new fractures count as events. Initial topology uncertainty is included in support error.
    delta=dict(x=xerr,v=verr,kinetic=(y[:,:,11]-r[:,:,11]).abs(),impulse=(y[:,:,12]-r[:,:,12]).abs(),
               extent=(y[:,:,10]-r[:,:,10]).abs(),tp=(pnew&tnew).sum(2),fp=(pnew&~tnew).sum(2),fn=(tnew&~pnew).sum(2),
               live=(present-support).abs().mean(2),missing=((~hit)&actual).float().mean(2),
               premature=(hit&(~actual)).float().mean(2),shape=(y[:,:,:5]-r[:,:,:5]).abs().mean(2))
    field=(truth["field"]-z["material"]).square().mean(1)
    gap=(truth["gap"].float()-z["prob"]).square().mean(1)
    return dict(**delta,material=field,topology=gap)


def cpu(q):
    if torch.is_tensor(q):return q.cpu()
    if isinstance(q,dict):return {k:cpu(v) for k,v in q.items()}
    return q


def register(seed,opened,active):
    api=runtime(seed)
    m,rig,cut,original,packets=opened
    target,sensor,p,amp,pictures=active
    z,x=frozen(api,m,rig,original,packets)
    if target.cut:
        moved,z=cut.transplant(m,original,z)
        assert all(torch.equal(p[k],t) for k,t in moved.items())
    return api,api.parent.parent.network(10),z,x


def configs(split):
    if split=="fit":return ("point",)
    if split in ("cal","dev","jointdev"):return ("point","prior","swap")
    return ("point","prior","swap","reset")


@torch.no_grad()
def simulate(split,idx,debug=False):
    tick=now();time=[]
    if split in ("test","width","both","blank","noise","notch","low","deform","twins"):locked()
    group=read(RECORD/(LINE+"-slate")/"slate_101.json")["result"]["group"]
    seeds=(SEEDS[idx%8],) if split=="fit" or debug else SEEDS
    keys=PRIMARY if split=="fit" else KEYS
    api=runtime(seeds[0])
    opened,active,private=specimen_group(api,split,idx*BATCH)
    m,rig,p,amp,pictures=active
    truth,real=private
    reference=share(real,p,keys,group)
    images=exposure(rig,reference["signal"],split,idx*BATCH)
    time0=now()
    stats=[];peak=reference["res"]
    for seed in seeds:
        t=now()
        api,net,field,x=register(seed,opened,active)
        ready=now()
        current={};extra={}
        for mode in configs(split):
            z=missing(api,m,p) if mode=="prior" else exchange(field) if mode=="swap" else field
            force=amp*0 if mode=="reset" else amp
            w=start(m,p,z,net,None,force)
            info,hist=foresight(m,rig,p,z,w,keys,group,images)
            info["errors"]=audit(m,hist,truth,reference,z)
            current[mode]=info
            peak=max(peak,hist["res"])
            del hist,w
        if JOINT:
            low,high=prestate(m,p,field,net,amp)
            visibility=(x[...,3]>0.).float().mean((1,2,3))
            signal=observe_after(m,rig,p,field,low,high,pictures,amp,visibility)
            extra["reader"]=signal
            for name,world in (("weak",low),("strong",high)):
                info,hist=foresight(m,rig,p,field,world,keys,group,images)
                info["errors"]=audit(m,hist,truth,reference,field)
                current[name]=info
                peak=max(peak,hist["res"]);del hist
        stats.append(cpu(dict(seed=seed,branches=current,**extra)))
        time.append(dict(seed=seed,infer=ready-t,continue_s=now()-ready))
        print(split,idx,seed,round(now()-tick,2),flush=True)
    stored=dict(keys=keys,results=stats,actual=reference["y"].cpu(),initial_damage=response(real,p)[:,10].cpu(),
                level=truth["level"].cpu(),amp=amp.cpu())
    path=file(split,idx)
    with path.open("xb") as stream:torch.save(stored,stream)
    return dict(split=split,index=idx,seeds=list(seeds),shape=list(m.shape),prepared=time0-tick,wall_s=now()-tick,
                sha=digest(path),bytes=path.stat().st_size,physics=peak,timing=time,families=BATCH,actions=3*len(keys),
                work_units=2*BATCH*len(keys)*3*(len(current)*len(seeds)+1),state_count=len(seeds)*2*BATCH)
