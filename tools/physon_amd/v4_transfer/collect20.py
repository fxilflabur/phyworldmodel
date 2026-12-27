"""Feature production. Independent physical siblings and legal sensor-only inputs."""
import torch
from gate32 import W,S,R,digest,read
from parents20 import C,strict,timed,solid,components,ancestors
from grid19 import observe
from families20 import family,design,geometry,probe_images,frames
from counts20 import PARTS,DEV,TRAIN,offset
from fork17 import unique
from monitor18 import predicted
from volume13 import DATES


def spatial(part,index,g,j,seed):
    code,quality=design(part,g,j)
    m,rig,_=geometry(code)
    d=family(m,part,g,j)
    probe=probe_images(rig,d,part,g,j)
    info=dict(geometry=code,quality=quality,site=len(m.core),edges=len(m.edges),
              surface=len(m.faces),assays=192,nominal=96,probe=float(d["probe_residual"].max()),family_count=32)
    if part=="B":
        x=observe(m,rig,d["prior"],solid(seed),probe,True)
        assert x[...,3].gt(0.).flatten(1).any(1).all()
        return dict(signal=x,skin=d["prior"]["shell"][:,m.faces].float(),table=d["prior"]["materials"],
                    field=d["field"],gap=d["gap"],kind=torch.full((64,),code,dtype=torch.long,device=m.device)),info
    model,opt=components(seed)
    signal,est=unique(model,d["prior"],probe,opt)
    views=frames(rig,d,g,j)
    baseline,record=predicted(model["geom"],model["rig"],model["net"],d["prior"],est,views)
    t=d["shock"][:,0:1]
    before=t>=t.new_tensor(DATES)[None]
    assert torch.equal(record["still"][before],record["kick"][before])
    assert not baseline["violations"].any()
    x=torch.cat((record["still"],record["kick"]))
    delta=t.new_tensor(DATES)[None]-t
    seen=(delta>0).float()
    onset=torch.cat((seen[:,:1],seen[:,1:]-seen[:,:-1]),1)
    sensor=torch.full_like(seen,float(quality in ("noise","both")))
    y=torch.stack((seen,onset,sensor),2)
    clean=torch.stack((0.*seen,0.*onset,sensor),2)
    info.update(first=int(t.min()),last=int(t.max()),histories=128)
    assert x.shape==(128,8,150,35)
    return dict(signal=x,target=torch.cat((clean,y))),info


@torch.no_grad()
def create(part,index):
    assert part in PARTS and not (R/"lock.json").exists()
    strict()
    g,j,seed=offset(part,index)
    if part=="E":
        from evidence20 import build_cache as maker
    elif part=="P":
        from shield20 import training_sheet as maker
    elif part=="V":
        from fracture20 import training_volume as maker
    else:
        maker=spatial
    t=C.now()
    (v,meta),profile=timed(lambda:maker(part,index,g,j,seed),64)
    assert all(a.isfinite().all() for a in v.values())
    path=S/f"work/{part}_{index}.pt"
    cpu={k:a.cpu().contiguous() for k,a in v.items()}
    tick=C.now()
    C.store(path,cpu)
    h=digest(path)
    finish=C.now()
    print("CACHE",part,index,g,round(profile["seconds"],3),meta,flush=True)
    return dict(part=part,index=index,source=g,offset=j,seed=seed,info=meta,profile=profile,sha=h,
                name=path.name,bytes=path.stat().st_size,total_s=finish-t,write_s=finish-tick,work_units=64)


def receipt(part,index):
    phase=("init" if index==0 else "cache")+("AB" if part in ("A","B") else part)
    return read(R/phase.lower()/f"data{part}_{index}.json")["result"]


def dataset(part,dev=False):
    shards=[]
    for index in range(0,DEV[part]) if dev else range(DEV[part],DEV[part]+TRAIN[part]):
        r=receipt(part,index)
        f=S/"work"/r["name"]
        assert r["sha"]==digest(f) and r["source"]==offset(part,index)[0]
        d=C.pack(f)
        if part=="B":
            from interior19 import pad_train
            d=pad_train(d)
        shards.append(d)
    return {k:torch.cat([d[k] for d in shards]).cuda(non_blocking=True) for k in shards[0]}
