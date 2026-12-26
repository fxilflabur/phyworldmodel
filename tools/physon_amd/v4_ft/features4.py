"""GPU resident teacher snapshots. Only physical tensors and causal prefixes are packed."""
import time
from pathlib import Path
import torch
import core32 as C
from inputs4 import source,COUNTS
from physics4 import inputs,plan,prepare_mesh,static_inputs,material_sequence,current,frame_inputs

FRAMES=(20,24,28,32,36,40,45,52)
FIRST=5
LIVE=("history","material","initial","node","edge","active","root","s","peak","frame","origin")
TARGET=("unit","mag","force","event","inc")
PUBLIC=("x","damage","first","axis","rate","ramp","A")
FITTING=PUBLIC+("internal","mag")


def location(i):
    assert 0<=i<=8
    return ("fit",64*i) if i<8 else ("dev",0)


def cache_path(group,i):
    assert group in ("fit","dev") and 0<=i<COUNTS[group] and i%16==0
    return C.S/f"work/obs_{group}_{i:04d}.pt"


def peaks(m,x,ticks):
    best=x.new_zeros(len(x),C.E)
    k=0
    for t in ticks:
        while k<t:
            n=min(16,t-k)
            sub=x[:,k:k+n].reshape(-1,C.N,2)
            best=torch.maximum(best,m.geometry(sub)[0].view(len(x),n,C.E).amax(1))
            k+=n
        yield best


@torch.no_grad()
def packed(m,d,off):
    c=plan(m,{name:d[name] for name in ("axis","rate","ramp","A")})
    x=d["x"]
    n=len(x)
    block=[]
    for f in range(FIRST,max(FRAMES)+1):
        t=f*4
        v=frame_inputs(m,c,x[:,t],x[:,t-4],x[:,t-8],d["first"]>t,f)
        block.append(v.half())
    hist=torch.stack(block,1)
    observed=[]
    initial=[]
    for at in (76,128):
        prefix=inputs(d,at)[0]
        observed.append(material_sequence(m,prefix,at).half())
        initial.append(static_inputs(m,c,prefix,at)[0].half())
    ticks=[4*f+(off+j)%4 for j,f in enumerate(FRAMES)]
    snaps=[]
    for j,(f,k,high) in enumerate(zip(FRAMES,ticks,peaks(m,x,ticks))):
        st,u=m.geometry(x[:,k])
        active=d["first"]>k
        node,edge=current(m,c,x[:,k],(x[:,k]-x[:,k-1])/.03,k,st,u,active,high)
        label=d["first"]==k+1
        inc=(d["damage"][:,k+1].float()-d["damage"][:,k].float()).clamp(0.,.01)
        assert not (label&~active).any()
        origin=32 if f>32 and (off+j)%2 else 19
        snaps.append(dict(node=node.half(),edge=edge.half(),active=active,root=m.pieces(active).to(torch.int16),
                          s=st,peak=high,frame=torch.full((n,),f,device=m.device,dtype=torch.long),
                          origin=torch.full((n,),origin,device=m.device,dtype=torch.long),
                          unit=u.half(),mag=d["mag"][:,k],force=d["internal"][:,k],event=label,inc=inc.half()))
    arrays={k:torch.stack([s[k] for s in snaps],1) for k in snaps[0]}
    arrays.update(history=hist,material=torch.stack(observed,1),initial=torch.stack(initial,1))
    assert set(arrays)==set(LIVE+TARGET)
    assert all(torch.isfinite(z).all() for z in arrays.values() if z.is_floating_point())
    return arrays


@torch.no_grad()
def serial_cache(job):
    split,start=location(job)
    m=prepare_mesh(C.Mesh())
    files=[]
    begin=C.now()
    for i in range(start,start+64,16):
        path=source(split,i)
        t0=C.now()
        data=C.load_part(path,keep=FITTING)
        ready=C.now()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        result=packed(m,data,i//16)
        b.record()
        done=C.now()
        cpu={k:torch.empty_like(t,device="cpu",pin_memory=True) for k,t in result.items()}
        for k,v in cpu.items():
            v.copy_(result[k],non_blocking=True)
        moved=C.now()
        f=cache_path(split,i)
        C.store(f,cpu)
        written=C.now()
        files.append(dict(file=f.name,sha=C.digest(f),size=f.stat().st_size,labels=int(cpu["event"].sum()),
                          live=int(cpu["active"].sum()),batch=16,examples=128,load_s=ready-t0,gpu_ms=a.elapsed_time(b),
                          compute_s=done-ready,copy_s=moved-done,write_s=written-moved,hash_s=C.now()-written))
        print("CACHE",f.name,files[-1]["labels"],round(files[-1]["compute_s"],3),flush=True)
        del data,result,cpu
    seconds=C.now()-begin
    return dict(split=split,start=start,files=files,work_units=512,targets=TARGET,features=LIVE,
                rate=512/seconds,seconds=seconds,peak_mib=torch.cuda.max_memory_allocated()/2**20)


def persist_pack(cpu,f,meta):
    write_start=time.perf_counter()
    C.store(f,cpu)
    written=time.perf_counter()
    sha=C.digest(f)
    return dict(file=f.name,sha=sha,size=f.stat().st_size,labels=int(cpu["event"].sum()),
                live=int(cpu["active"].sum()),batch=16,examples=128,**meta,
                write_s=written-write_start,hash_s=time.perf_counter()-written)


@torch.no_grad()
def cache(job):
    from concurrent.futures import ThreadPoolExecutor
    split,start=location(job)
    if job==0:
        return serial_cache(job)
    m=prepare_mesh(C.Mesh())
    files=[]
    pending=[]
    buffers=[None,None]
    begin=C.now()
    with ThreadPoolExecutor(2) as pool:
        for j,i in enumerate(range(start,start+64,16)):
            path=source(split,i)
            t0=C.now()
            data=C.load_part(path,keep=FITTING)
            ready=C.now()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            result=packed(m,data,i//16)
            b.record()
            done=C.now()
            if len(pending)==2:
                files.append(pending.pop(0).result())
            slot=j%2
            free=C.now()
            if buffers[slot] is None:
                buffers[slot]={k:torch.empty_like(t,device="cpu",pin_memory=True) for k,t in result.items()}
            cpu=buffers[slot]
            for k,v in cpu.items():
                v.copy_(result[k],non_blocking=True)
            moved=C.now()
            assert all(cpu[k].shape==v.shape for k,v in result.items())
            meta=dict(load_s=ready-t0,gpu_ms=a.elapsed_time(b),compute_s=done-ready,
                      wait_s=free-done,copy_s=moved-free)
            pending.append(pool.submit(persist_pack,cpu,cache_path(split,i),meta))
            del data,result
        files.extend(w.result() for w in pending)
    seconds=C.now()-begin
    return dict(split=split,start=start,files=files,work_units=512,targets=TARGET,features=LIVE,
                rate=512/seconds,seconds=seconds,peak_mib=torch.cuda.max_memory_allocated()/2**20)


def dataset(split,shards=None):
    assert split in ("fit","dev")
    n=COUNTS[split] if shards is None else 16*shards
    assert 0<n<=COUNTS[split]
    dest={}
    begin=C.now()
    for i in range(0,n,16):
        path=cache_path(split,i)
        z=C.pack(path)
        assert set(z)==set(LIVE+TARGET)
        if not dest:
            dest={k:torch.empty(n,*v.shape[1:],device="cuda",dtype=v.dtype) for k,v in z.items()}
        for k,v in z.items():
            dest[k][i:i+16].copy_(v)
        del z
    ready=C.now()-begin
    return dest,dict(n=n*8,rows=n,seconds=ready,bytes=sum(v.numel()*v.element_size() for v in dest.values()))


def sample(m,z,idx):
    i,j=idx//8,idx%8
    f=z["frame"][i,j]
    start=z["origin"][i,j]
    t=f[:,None]-15+m.time_axis[None]
    obs=(start==32).long()
    x={k:z[k][i,j] for k in ("node","edge","active","root","s","peak")}
    x.update(history=z["history"][i[:,None],t-FIRST].float(),forecast=t>start[:,None],
             material=z["material"][i,obs].float(),initial=z["initial"][i,obs].float())
    x["node"],x["edge"],x["root"]=x["node"].float(),x["edge"].float(),x["root"].long()
    return x,{k:z[k][i,j] for k in TARGET}
