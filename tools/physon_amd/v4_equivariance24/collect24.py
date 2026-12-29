"""Builder for non-test supervision. Batch IDs, geometry and parent seeds are independent of the hidden field."""
import torch
from env24 import ROOT,read,write,sha,clock,runtime,SEEDS
from families24 import acquire,KIND
from signals24 import basis
from world24 import observe

SCHEDULE=("base","trio","tie","trio","cross","trio","near","trio","base","trio","cross","noise")
COUNT={"fit":96,"validation":12,"calibration":12}


def plan(stage,index):
    if stage not in COUNT or not 0<=index<COUNT[stage]:
        raise ValueError("No score partitions are available for training")
    panel=SCHEDULE[index%len(SCHEDULE)]
    group=index//len(SCHEDULE)
    code=(0,0,0,0,1,2,3,0)[(group+index)%8] if stage=="fit" else 0
    seed=SEEDS[(index+group*3)%8]
    return panel,code,seed


@torch.no_grad()
def produce(app,stage,mode,start,n,code):
    start_t=clock()
    m,rig,p,frames,z,perm,res=acquire(app,stage,mode,start,n,code)
    t1=clock()
    x=observe(m,rig,p,app.physics,frames,True)
    t2=clock()
    v=basis(m,p,app.physics,x)
    t3=clock()
    visible=p["shell"][:,m.faces]
    table=p["materials"]
    tensors=dict(signal=x,skin=visible,materials=table,prob=z["prob"],absent=z["absent"],**v)
    assert all(t.isfinite().all() for t in tensors.values())
    assert (x[...,3].flatten(1).sum(1)>0).all()
    o={k:((u.half() if k in ("signal","node","typed","link") else u).cpu().contiguous()) for k,u in tensors.items()}
    t4=clock()
    return o,dict(stage=stage,mode=mode,code=code,n=n*2,families=n,start=start,seed=app.seed,
             capture=t1-start_t,baseline=t2-t1,signals=t3-t2,to_host=t4-t3,residual=float(res.max()),
             mean=float(x[...,:3].abs().mean()),mass_error=float((z["prob"].sum(2)-1.).abs().max()))


def write_sample(dest,batch,info):
    dest.parent.mkdir(exist_ok=True,parents=True)
    t=clock()
    with dest.open("xb") as f:
        torch.save(batch,f)
    h=sha(dest)
    return dict(info,bytes=dest.stat().st_size,file=dest.name,sha=h,io=clock()-t)


def collect(item):
    if item["op"]=="data_test":
        app=runtime()
        results=[]
        for j,n in enumerate((32,64,128,192,128,192,192)):
            torch.cuda.reset_peak_memory_stats()
            t=clock()
            d,values=produce(app,"development","trio",j*256,n,0)
            info=write_sample(ROOT/"data"/"development"/f"batch{j}.pt",d,values)
            info.update(seconds=clock()-t,peak=torch.cuda.max_memory_allocated()/1048576)
            info["rate"]=2*n/info["seconds"]
            print("DATA",j,2*n,info["rate"],info["peak"],flush=True)
            results.append(info)
        return dict(trials=results)
    index=item["index"]
    stage=item["stage"]
    mode,code,seed=plan(stage,index)
    n=item["families"]
    app=runtime(seed)
    t=clock()
    d,info=produce(app,stage,mode,256*index,n,code)
    row=write_sample(ROOT/"data"/stage/f"part{index:04d}.pt",d,info)
    row["rate"]=2*n/(clock()-t)
    return dict(row,summary=[stage,mode,code,n,round(row["rate"],2)])
