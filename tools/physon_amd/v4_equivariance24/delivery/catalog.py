"""Additional typed API tests and archived non-scoring samples, scoped to the two sealed networks."""
import sys,os
from pathlib import Path
import numpy as np
import torch
BASE=Path(os.environ["RUN24"])
PVER="0c3d97929a31a2a1"
RVER="864b184ca3992f76"
sys.path.insert(0,str(BASE/"source"/PVER))
sys.path.insert(0,str(BASE/"source"/RVER))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from env24 import ROOT,SEEDS,runtime,clock,write,sha,numpy,save,read
from ft24 import PINS
for k,ref in PINS.items():
    assert sha(BASE/"private"/(k+".json"))==ref
for name in (PVER,RVER):
    dest=BASE/"source"/name
    for key,value in read(dest/"manifest.json").items():
        assert sha(dest/key)==value


def init(seed):
    app=runtime(seed)
    from train24 import load_model
    from update24 import materialize
    old=read(ROOT/"private/primary.json")
    new=read(ROOT/"private/revision.json")
    nets=dict(set=load_model(seed,"set",lock=old),slot=load_model(seed,"slot",lock=old),
              refined=materialize(seed,"residual",lock=new))
    config=dict(set=old["policy"]["set"],slot=old["policy"]["slot"],refined=new["policy"]["residual"])
    return app,nets,config


def augment(m,p,shuffle_seed):
    # Add one live alias and one masked, physically distinct option.
    from world24 import relabel
    mat=p["materials"]
    n,k=mat.shape[:2]
    g=np.random.default_rng(shuffle_seed)
    other=torch.as_tensor(g.uniform(.025,.975,(n,1,2)),dtype=torch.float32,device=m.device)
    expanded=torch.cat((mat,mat[:,:1],other),1)
    shell=p["shell"]
    convert=(shell==0)&(torch.arange(m.n,device=m.device)[None]%2==0)
    fresh=dict(p,shell=torch.where(convert,k,shell),materials=expanded)
    mask=torch.ones(n,k+2,device=m.device,dtype=torch.bool)
    mask[:,-1]=False
    order=torch.as_tensor(np.stack([g.permutation(k+2) for _ in range(n)]),device=m.device,dtype=torch.long)
    return relabel(fresh,order),mask.gather(1,order),order


def hidden_input(p):
    # A distinct active slot not present anywhere in the exterior.
    assert p["materials"].size(1)>=3
    return torch.ones_like(p["materials"][:,:,0],dtype=torch.bool)


@torch.no_grad()
def case(mode,idx=0):
    apps=[init(s) for s in SEEDS]
    from families24 import acquire
    from names24 import unique_vocab,report_mass
    from compare24 import posterior
    from world24 import simulate
    m,rig,p,images,truth,_,assay=acquire(apps[0][0],"controls",mode,24000+idx*32,32)
    n,k=p["materials"].shape[:2]
    q,active,order=augment(m,p,[20261224,idx,k])
    q0,a0=unique_vocab(m,p)
    q1,a1=unique_vocab(m,q,active)
    q2,a2=unique_vocab(m,q,hidden_input(q))
    assert q1["materials"].size(1)==k and q2["materials"].size(1)==k+1
    broken=active.clone()
    broken[torch.arange(n,device=m.device),q["shell"][:,0]]=False
    try:
        unique_vocab(m,q,broken)
    except ValueError:
        pass
    else:
        raise RuntimeError("Inactive slot was incorrectly allowed")
    values=[]
    for app,models,policy in apps:
        subset={a:b for a,b in models.items() if a!="slot"}
        results=[posterior(app,m,rig,b,images,subset,policy,False,True)[0] for b in (q0,q1,q2)]
        data={}
        for name in ("set","refined"):
            y0,y1,y2=[z[name] for z in results]
            def align(item,mapping):
                ext=report_mass(item["prob"],mapping)
                return ext.gather(2,order.argsort(1)[:,None].expand(-1,len(m.core),-1))
            ext1,ext2=align(y1,a1),align(y2,a2)
            collapse=ext1[:,:,:k].clone()
            collapse[:,:,0]+=ext1[:,:,k]
            assert not ext1[:,:,-1].any()
            assert torch.equal(ext1[:,:,0],ext1[:,:,k])
            u,v,t=[simulate(m,pub,app.physics,est) for pub,est in ((q0,y0),(q1,y1),(q2,y2))]
            maximum=lambda z:z.abs().flatten(1).amax(1)
            metrics=dict(mass=maximum(y0["prob"].double()-collapse),missing=maximum(y0["gaps"]-y1["gaps"]),
                first=(u["first"]!=v["first"]).sum(1),x=maximum(u["x"]-v["x"]),v=maximum(u["v"]-v["v"]),
                impulse=(u["impulse"]-v["impulse"]).abs(),unused=ext1[:,:,-1].mean(1),additional=ext2[:,:,-1].mean(1),
                new_shift=maximum(u["x"]-t["x"]),new_time=(u["first"]!=t["first"]).sum(1))
            data.update({name+"_"+key:numpy(value) for key,value in metrics.items()})
        values.append(data)
    arrays={z:np.stack([q[z] for q in values]) for z in values[0]}
    path=ROOT/"products/catalog"/f"{mode}.npz"
    save(path,**arrays)
    return dict(mode=mode,n=n,k=k,start=24000+idx*32,seed=list(SEEDS),sha=sha(path),file=path.name,
               assay=float(assay.max()),summary={s:float(v.max()) for s,v in arrays.items() if s.endswith(("_x","_first","_mass","_missing"))})
