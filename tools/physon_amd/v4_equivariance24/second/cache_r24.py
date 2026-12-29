"""New families, frozen posterior and matched residual/no-residual training features."""
import os
from pathlib import Path
import torch
from env24 import ROOT,SEEDS,clock,read,write,runtime,sha
from families24 import acquire
from world24 import observe
from signals24 import basis
from network24 import predict,make_features
from train24 import load_model

PANELS=("base","cross","trio","tie","trio","cross","base","near","trio","noise","trio","base")
NSET=dict(expansion=84,expval=12,expcal=12)
MODELS={}


def first(seed):
    if seed not in MODELS:
        policy=read(ROOT/"private/primary.json")
        main=load_model(seed,"set",lock=policy)
        MODELS[seed]=(runtime(seed),main,policy["policy"]["set"])
    return MODELS[seed]


def prepare(stage,j,n):
    mode=PANELS[j%12]
    code=(0,0,0,0,0,1,2,3)[(j+j//12)%8] if stage=="expansion" else 0
    seed=SEEDS[(j+3*(j//12))%8]
    app,net,cfg=first(seed)
    t=clock()
    m,rig,p,ims,truth,_,res=acquire(app,stage,mode,j*256+8192,n,code)
    acquired=clock()
    raw=observe(m,rig,p,app.physics,ims,True)
    f0=basis(m,p,app.physics,raw)
    z=predict(m,net,make_features(m,p,raw,f0),*cfg)
    midpoint=clock()
    updated=basis(m,p,app.physics,raw,z)
    features=clock()
    arrays=dict(materials=p["materials"],q=z["prob"],g=z["gaps"],prob=truth["prob"],absent=truth["absent"])
    for label,src in (("original",f0),("residual",updated)):
        arrays.update({label+"_"+k:v.half() for k,v in src.items()})
    assert all(v.isfinite().all() for v in arrays.values())
    arrays={k:v.cpu().contiguous() for k,v in arrays.items()}
    stored=clock()
    path=ROOT/"data"/stage/f"set{j:03d}.pt"
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as f:
        torch.save(arrays,f)
    signature=sha(path)
    done=clock()
    return dict(stage=stage,mode=mode,index=j,code=code,seed=seed,families=n,n=2*n,start=j*256+8192,
         file=path.name,sha=signature,size=path.stat().st_size,acquire=acquired-t,first=midpoint-acquired,
         second=features-midpoint,transfer=stored-features,io=done-stored,seconds=done-t,
         rate=2*n/(done-t),peak=torch.cuda.max_memory_allocated()/1048576,
         assay=float(res.max()),delta=float((f0["link"]-updated["link"]).abs().mean()),
         summary=[mode,n,round(2*n/(done-t),2)])


@torch.no_grad()
def create(item):
    if item["op"]=="baseline2":
        rows=[]
        for j,n in enumerate((16,32,64,128,128,128)):
            torch.cuda.reset_peak_memory_stats()
            q=prepare("bench",j+24,n)
            rows.append(q)
            print("BENCH",n,q["rate"],q["peak"],flush=True)
        return dict(rows=rows)
    stage,j=item["stage"],item["index"]
    assert stage in NSET and 0<=j<NSET[stage]
    return prepare(stage,j,128)


def inventory(job):
    from shutil import copyfile
    cache=Path(os.environ["TEMP24"])/"stage2"
    path=ROOT/"records"/job
    rec=read(path/"done.json")
    assert rec["ok"]
    items={g:[] for g in NSET}
    for j in rec["completed"]:
        q=read(path/f"ok-{j:04d}.json")["result"]
        items[q["stage"]].append(q)
    for stage,rows in items.items():
        rows.sort(key=lambda r:r["index"])
        assert [r["index"] for r in rows]==list(range(NSET[stage]))
        for row in rows:
            src=ROOT/"data"/stage/row["file"]
            assert sha(src)==row["sha"]
            dst=cache/stage/row["file"]
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists(): copyfile(src,dst)
            assert sha(dst)==row["sha"]
    write(ROOT/"data/revision.json",dict(job=job,items=items))
    print("CACHE",sum(q["n"] for rows in items.values() for q in rows),sum(q["size"] for rows in items.values() for q in rows))
