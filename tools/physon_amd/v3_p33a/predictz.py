"""Pre-test numerical parity and paired same-card spatial comparisons."""
from pathlib import Path
import numpy as np
import torch
import core32 as C
import panelz
from datax import S32,FIELDS,restored,parent,join
from spatial import TYPES,Spatial,attach
from fastz import FlatSpatial
from heads32 import Hazard
from engine32 import user_inputs,Mode,forecast
from loopz import simulate
from run32 import configure
from inspectx import timed,physical_settings
from measurex import scene,truth

BASIC=("record","A0","A1","Mean","A2","A3","A4")
EXTRA=("F0","A2random","A2strain","A2full")
AT=C.EARLY


def paths(a):
    return BASIC+EXTRA if a=="D" else BASIC


def read_head(a,seed):
    f=C.S/f"models/{a}_{seed}.pt"
    rec=C.utc_job("fit","train"+a,seed)
    assert C.digest(f)==rec["weights"]
    return C.pack(f)


def build(arm,seed,flat):
    base,cfg=restored(arm,seed)
    models={k:base for k in ("record","A0","A1")}
    state=read_head(arm,seed)
    for kind in TYPES:
        cls=FlatSpatial if flat[kind] else Spatial
        head=cls(kind)
        head.load_state_dict(state[kind])
        models[kind]=(*base[:3],head.eval().requires_grad_(False).cuda())
    if arm=="D":
        f=Hazard()
        f.load_state_dict(read_head("F",seed)["F0"])
        models["F0"]=(base[0],base[1],f.eval().requires_grad_(False).cuda(),base[3])
        for name in ("A2full","A2random","A2strain"):
            models[name]=models["A2"]
    return models,physical_settings(cfg),cfg["fit_hash"]


def session(m,nets,view,p,beta,kind,seed,stop=256):
    torch.cuda.reset_peak_memory_stats()
    begin=torch.cuda.memory_allocated()/2**20
    out,stats=timed(lambda:simulate(m,nets,*view,AT,p,beta,kind=kind,random_seed=seed,stop=stop))
    stats.update(allocated=begin,reads=int(out["reads"]),eligible=int(out["eligible"]),steps=stop-AT)
    limit=(stop-AT)*stats["n"]*(C.E//5)
    reads=stats["reads"]
    if kind in ("record","A0","F0"):
        assert reads==0
    elif kind=="A2full":
        assert reads==stats["eligible"] and reads>0
    else:
        assert 0<reads<=min(limit,stats["eligible"])
    return out,stats


def parity(y,z):
    return {k:bool(torch.equal(y[k],z[k])) for k in ("x","v","first","cum")}


@torch.no_grad()
def integrity(seed):
    configure()
    panelz.dependencies()
    panelz.trained()
    start=C.now()
    m=attach(C.Mesh())
    fs=[S32/f"data/dev_{i:04d}.pt" for i in range(0,64,16)]
    index=parent()["train_data"]
    assert all(C.digest(f)==index[f.name] for f in fs)
    d=join(fs,FIELDS)
    view=user_inputs(d,AT)
    normal,(policy,beta),signature=build("D",seed,{k:False for k in TYPES})
    fast,_,_=build("D",seed,{k:True for k in TYPES})
    setup=C.now()-start
    refs={}
    cost=0
    for kind in ("record","A0","A1"):
        expected=forecast(m,normal[kind],*view,AT,Mode(commit=kind!="record",refine=kind=="A1"),**policy,beta=beta)
        actual,stats=session(m,normal[kind],view,policy,beta,kind,seed)
        agree=parity(expected,actual)
        assert all(agree.values()),(kind,agree)
        refs[kind]=dict(parity=agree,stats=stats)
        cost+=128
        del actual,expected
    bench={}
    chosen={}
    for j,k in enumerate(TYPES):
        # Warm both implementations with the same real graph and no extra training.
        for model in (normal[k],fast[k]):
            warm,_=session(m,model,view,policy,beta,k,seed,stop=84)
            del warm
        order=("standard","flat") if j%2==0 else ("flat","standard")
        both={}
        sample={}
        for how in order:
            model=(normal if how=="standard" else fast)[k]
            a,measure=session(m,model,view,policy,beta,k,seed)
            both[how]=a
            sample[how]=measure
        s,t=both["standard"],both["flat"]
        flags=parity(s,t)
        ratio=sample["standard"]["seconds"]/sample["flat"]["seconds"]
        chosen[k]=bool(all(flags.values()) and ratio>1.02)
        bench[k]=dict(order=order,match=flags,max_abs_x=float((s["x"]-t["x"]).abs().max()),
                      different_times=int((s["first"]!=t["first"]).sum()),speedup=ratio,stats=sample)
        print("GATHER",k,chosen[k],round(ratio,3),flags,flush=True)
        del a,s,t,both
        cost+=128
    # A batch-size change is not an optimization here. Keep B64 for all paired scores.
    changed={k:v.clone() for k,v in d.items()}
    changed["first"][changed["first"]>AT]=AT+1
    changed["v"].zero_()
    changed["x"][:,AT+1:]=float("nan")
    altered=user_inputs(changed,AT)
    assert all(torch.equal(a[k],b[k]) for a,b in zip(view,altered) for k in a)
    base=fast if chosen["A4"] else normal
    clean,_=session(m,base["A4"],view,policy,beta,"A4",seed,stop=108)
    dirty,_=session(m,base["A4"],altered,policy,beta,"A4",seed,stop=108)
    blocked=parity(clean,dirty)
    assert all(blocked.values())
    del clean,dirty
    probes={}
    for k in EXTRA:
        ref=fast if chosen["A2"] else normal
        y,stats=session(m,ref[k],view,policy,beta,k,seed,stop=100)
        probes[k]=stats
        del y
    return dict(status="PASS",work_units=cost,arm="D",seed=seed,source="dev",signature=signature,setup_s=setup,
                parent_check=refs,flat=chosen,checks=bench,blocked=blocked,probes=probes,elapsed_s=C.now()-start)


@torch.no_grad()
def evaluate(arm,seed):
    configure()
    start=C.now()
    seal=panelz.check()
    flat=C.utc_job("integrity","verifyZ",42)["flat"]
    m=attach(C.Mesh())
    models,(policy,beta),parent_sha=build(arm,seed,flat)
    timing=[]
    rows=[]
    names=paths(arm)
    if seed%2:
        names=names[::-1]
    setup=C.now()-start
    warm_s=0.
    for batch in range(5):
        begin=C.now()
        d=panelz.load_cases(batch)
        inputs=user_inputs(d,AT)
        ready=C.now()
        if not batch:
            # Warm every distinct route. These eight-substep previews carry no scores.
            for kind in names:
                y,_=session(m,models[kind],inputs,policy,beta,kind,seed,stop=84)
                del y
            warm_s=C.now()-ready
        result={"mode":d["mode"].cpu().numpy(),"valid":truth(d,AT)[1].cpu().numpy()}
        logs={}
        ix=(batch+seed-42)%len(names)
        for kind in names[ix:]+names[:ix]:
            y,perf=session(m,models[kind],inputs,policy,beta,kind,3290000+100*batch+seed)
            t=C.now()
            result[kind]=scene(m,y,d,policy["scale"],AT)
            perf["score_s"]=C.now()-t
            logs[kind]=perf
            del y
        rows.append(result)
        timing.append(dict(offset=64*batch,load_s=ready-begin,elapsed_s=C.now()-begin,branches=logs))
        print("PAIRED",arm,seed,batch,round(timing[-1]["elapsed_s"],2),flush=True)
        del inputs,d
    path=C.S/f"stats/roll{arm}_{seed}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**{k:np.concatenate([v[k] for v in rows]) for k in rows[0]})
    n=len(names)*320
    return dict(arm=arm,seed=seed,work_units=n,scored_steps=n*180,n=320,elapsed_s=C.now()-start,
                original=parent_sha,policy=policy,flat=flat,setup_s=setup,warm_s=warm_s,
                weights=seal["weights"][f"{arm}_{seed}.pt"],panel=C.digest(C.RECORDS/"spatial.json"),
                groups=timing,stats_sha=C.digest(path))
