"""Independent family shards, each sibling remains within one statistical unit."""
import torch
from trial import read,now,SEEDS,S,RECORD,digest,locked,profile
from apparatus import specimen_group
from evidence import BATCH,prestate,observe_after,analytic
from world import runtime,frozen,encode,packed,energy,domain,decode,unpacked,commit,fork


def cache(split,index):
    return S/"cache"/f"{split}_{index:04}.pt"


def hidden(api,opened,active):
    m,rig,cut,p,im=opened
    geo,sensor,public,amp,images=active
    field,x=frozen(api,m,rig,p,im)
    if geo.cut:public,field=cut.transplant(m,p,field)
    low,high=prestate(geo,public,field,api.parent.parent.network(10),amp)
    visibility=(x[...,3]>0.).float().mean((1,2,3))
    data=observe_after(geo,sensor,public,field,low,high,images,amp,visibility)
    return data,(field,x,low,high)


def grade(d,z):
    field,x,l,h=z
    private,reference=d
    states=[l,h,reference];m=reference.m
    keep=(m.a<m.bound)&(m.b<m.bound)
    truth=reference.live[:,keep].float()
    errors=[]
    for world in (l,h):
        estimate=world.live[:,keep].float()
        motion=(world.x[:,m.faces]-reference.x[:,m.faces]).norm(dim=2).mean(1)
        err=(estimate-truth).square().mean(1)
        errors.extend([motion,err])
    difference=(l.live[:,keep]!=h.live[:,keep]).float().mean(1)
    missing=((reference.first[:,keep]>0)&(reference.first[:,keep]<=44)).sum(1).float()
    return dict(label=(1-private["level"]).float(),contrast=difference,moves=torch.stack(errors,1),
                damage=missing,charge=(field["material"]-private["field"]).square().mean(1),
                connection=(field["prob"]-private["gap"].float()).square().mean(1))


@torch.no_grad()
def create(split,index,benchmark=False):
    seed=SEEDS[index%8]
    t=now();api=runtime(seed)
    opened,active,private=specimen_group(api,split,index*BATCH)
    mid=now()
    seeds=(seed,) if split=="fit" else SEEDS
    stack=[]
    for s in seeds:
        data,z=hidden(runtime(s),opened,active)
        target=grade(private,z)
        assert all(v.isfinite().all() for v in (*data.values(),*target.values()))
        stack.append({k:v.cpu() for k,v in {**data,**target}.items()})
    stop=now()
    raw=cache(split,index)
    with raw.open("xb") as f:torch.save(dict(seeds=seeds,values=stack),f)
    pred=analytic(data,4)
    result=dict(split=split,shard=index,seed=seed,families=BATCH,observed=float(data["context"][:,2].mean()),
                visible=float(data["context"][:,7].mean()),broken=float(target["damage"].mean()),
                separation=float(target["contrast"].mean()),explicit=float((pred-target["label"]).square().mean()),
                min_s=float(data["context"][:,0].min()),max_s=float(data["context"][:,0].max()),
                reference_s=mid-t,encode_s=stop-mid,total_s=now()-t,sha=digest(raw),work_units=BATCH*2*len(seeds))
    print(result,flush=True)
    return result


@torch.no_grad()
def trial(seed):
    api=runtime(seed);results=[]
    for i,height in enumerate((.24,.46,.70,.92)):
        opened,active,private=specimen_group(api,"probe",i*BATCH,amp=height)
        data,z=hidden(api,opened,active);y=grade(private,z)
        pred=analytic(data,4)
        row=dict(height=height,broken=float(y["damage"].mean()),visible=float(data["context"][:,2].mean()),
                 agreement=float(((pred>.5)==(y["label"]>.5)).float().mean()),
                 mse=float((pred-y["label"]).square().mean()),split=float(y["contrast"].mean()))
        print(row,flush=True);results.append(row)
    return dict(fields=results,work_units=BATCH*2*len(results))
