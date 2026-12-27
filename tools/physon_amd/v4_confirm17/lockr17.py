"""Freeze a new family panel after model, policy, statistics and development checks."""
import sys
import torch
import numpy as np
from gate32 import W,S,R,digest,read,success,persist
from confirm14 import transfer,write,image_hash
from design17 import DATA2,SIZES,IDS,SPLITS,ARMS,SOURCES,SEEDS,RNG,jobs
from origin17 import C,Mesh3,Rig,check,strict
from twins17 import specimen,images,parent,SEAL,SPACE
from preflight17 import RECHECK
from datax import Reference,check_answer,schedule
from inputs7 import materials


def lock():
    check(True)
    old=parent()
    success("test",4)
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    z=read(R/"strategy.json")
    for stage in (16,17):
        for seed in (101,102):
            q=read(R/f"test/test{stage}_{seed}.json")["result"]
            assert q["status"]=="PASS" and q["source"]=="dev" and q["audit"]["equal"]
            assert q["strategy"]==digest(R/"strategy.json")
    assert z["parent"]==SEAL and len(z["weights"])==16 and len(z["features"])==66
    assert tuple(z["policy"]["17"])==RECHECK and z["policy"]["coarse"]==old["policy"]["17"]
    for source,items in (("models",z["weights"]),("work",z["features"])):
        for name,h in items.items():
            assert digest(S/source/name)==h
    programs={str(p.relative_to(W)):digest(p) for k in ("src","protocol") for p in (W/k).glob("*") if p.is_file()}
    assert all("src/"+k+".py" in programs for k in ("predict17","statistics17","design17","preflight17"))
    persist("lock",dict(parent=SEAL,programs=programs,weights=z["weights"],strategy=digest(R/"strategy.json"),
             policy=z["policy"],arms=ARMS,seeds=SEEDS,material=[IDS,DATA2],simulation=SPACE,
             random=RNG,sources=SOURCES,draws=50000))
    print("LOCK",digest(R/"lock.json"),z["policy"],flush=True)


def sealed():
    z=read(R/"lock.json")
    assert z["strategy"]==digest(R/"strategy.json") and z["parent"]==SEAL
    assert all(digest(W/k)==h for k,h in z["programs"].items())
    parent()
    return z


def sheet(group,i):
    j=SPLITS.index(group)
    config=schedule(DATA2+j,SIZES[j])
    if group=="low":
        config["strain_rates"]=np.random.default_rng(DATA2+3).uniform(.018,.030,64).astype(np.float32)
    sigma=.35 if group=="stress" else .25
    m=C.Mesh()
    sim=Reference(m)
    pieces=[]
    for start in range(i,i+64,16):
        params={k:v[start:start+16] for k,v in config.items()}
        ids=IDS[j]+np.arange(start,start+16)
        d=sim.simulate_batch(ids,hetero=sigma,**params)
        mat=materials(ids,params,sigma)
        check_answer(m,d,dict(k=mat[...,0],crit=mat[...,1]))
        assert torch.equal(torch.einsum("nj,bkj->bnk",m.ref,d["A"]),d["axis"])
        val={k:d[k].cpu().clone() for k in ("A","axis","rate","ramp")}
        val.update(true_k=mat[...,0].contiguous().cpu(),x=d["x"][:,::4].contiguous().cpu(),v=d["v"][:,::4].contiguous().cpu(),first=d["first"].cpu(),
                   mode=torch.tensor(params["load_modes"]))
        pieces.append(val)
    ans={k:torch.cat([q[k] for q in pieces]).cuda() for k in pieces[0]}
    noise=np.empty((64,4,C.N,2),np.float32)
    seen=np.empty((64,4,C.N),bool)
    probe=np.empty((64,4,C.E),bool)
    for k in range(64):
        rng=np.random.default_rng([DATA2+10+j,i+k])
        seen[k]=rng.random((4,C.N))<(.4 if group=="stress" else .6)
        noise[k]=rng.normal(0.,.0016 if group=="stress" else .0008,(4,C.N,2))
        probe[k]=rng.random((4,C.E))<.5
    ans.update(noise=torch.as_tensor(noise,device="cuda"),seen=torch.as_tensor(seen,device="cuda"),
               probe=torch.as_tensor(probe,device="cuda"))
    return ans



def inputs(stage,d,rig,group,start):
    if stage==17:
        return None,"none"
    frames,shots=images(rig,d,group,start)
    return (frames,shots),image_hash(frames+shots["quiet"]+shots["flex"])


@torch.no_grad()
def generate(stage,j):
    strict()
    sealed()
    g,i=SOURCES[stage][j]
    begin=C.now()
    info={}
    if stage==16:
        m=Mesh3("cuda")
        rig=Rig(m)
        d=specimen(m,g,i)
        assert (d["field"][::2]!=d["field"][1::2]).any(1).all()
        info.update(nondestructive=True,probe_worlds=192,probe_residual=float(d["probe_residual"].max()),
                    twins=True,mean_gaps=float(d["gap"].float().sum(1).mean()),kick=float(d["kick"].norm(dim=-1).mean()))
        assert d["kick"][:,:m.bound].mean(1).abs().max()<2e-6 and info["probe_residual"]<=2e-5
        mid=C.now()
        _,h=inputs(stage,d,rig,g,i)
        info.update(hit=[int((d[c]["hit"]<=160).sum()) for c in ("quiet","flex")])
        assert info["hit"]==([0,0] if g=="miss" else [64,64])
        labels=d["layout"]
    else:
        d=sheet(g,i)
        labels=d["mode"]
        mid=C.now()
        h="none"
        info.update(material_start=IDS[SPLITS.index(g)]+i)
    captured=C.now()
    item=write(stage,j,"repeat",d)
    return dict(stage=stage,group=g,start=i,count=len(labels),file=item,work_units=64,source=h,
        layout=np.bincount(labels.cpu().numpy(),minlength=6).tolist(),prepare=mid-begin,sensor_s=captured-mid,
        write_s=C.now()-captured,**info)


def panel():
    q=sealed()
    pending=success("new",sum(map(len,SOURCES.values())))
    assert pending["registered"]>q["at"]
    data={}
    totals={}
    for stage,items in SOURCES.items():
        groups={}
        for j,(g,i) in enumerate(items):
            r=read(R/f"new/new{stage}_{j}.json")["result"]
            assert (r["stage"],r["group"],r["start"])==(stage,g,i)
            assert r["count"]==(32 if stage==16 else 64)
            if stage==16:
                assert r["twins"] and r["nondestructive"]
            meta=r["file"]
            assert meta["name"] not in data and digest(S/"data"/meta["name"])==meta["sha"]
            data[meta["name"]]=meta
            groups[g]=groups.get(g,np.zeros(6,dtype=int))+np.array(r["layout"])
        for g,counts in groups.items():
            n={"main":512 if stage==17 else 256,"miss":64,"low":64,"stress":128}[g]
            assert counts.tolist()==([0,0,0,0,64,64] if g=="stress" and stage!=17 else [n//4]*4+[0,0])
        totals[stage]={k:a.tolist() for k,a in groups.items()}
    persist("panel",dict(files=data,layout=totals,independent=1152,worlds=1600,lock=digest(R/"lock.json")))
    print("INDEPENDENT",len(data),sum(q["bytes"] for q in data.values()),flush=True)


def fetch(stage,j):
    f=S/f"data/repeat{stage}_{j}.pt"
    x=read(R/"panel.json")
    assert x["lock"]==digest(R/"lock.json") and x["files"][f.name]["sha"]==digest(f)
    return transfer(C.pack(f),"cuda")


if __name__=="__main__":
    phase=sys.argv[1]
    if phase in ("new","score"):
        import pool14
        pool14.matrix=jobs
        pool14.run(phase)
    else:
        {"lock":lock,"panel":panel,"check":sealed}[phase]()
