"""Read-only composition of two sealed inference workflows. Separate, disjoint end-to-end holdout."""
import os,sys
from pathlib import Path
import torch
import numpy as np
from env24 import ROOT,SRC,runtime,read,sha,save,numpy,clock

LOCKS={"primary":"a4d55d952b934c441c70199a75089fb73b2ec11f8416b41b317651d880bfe317",
       "revision":"73f249758e5bec722b921ed8ecc205717c17fe9596c80d10348daa8f4fd807fb",
       "multi":"67995006ebdf30ca68c79eb60db2c3c94622a392d15bc971cb68a3875dce9b16"}
MROOT=Path(os.environ.get("TRANSFER25",ROOT.parent/"physon-ft25-20261229"))
SEEDS=(101,102,103,104)
PANELS=dict(base=128,cross=128,trio=128,long=128,tie=64,five=64)
COLLECTION={}
CONFIG={}


def check_sources():
    for key in ("primary","revision","multi"):
        path=MROOT/"private/multi/test/lock.json" if key=="multi" else ROOT/"private"/(key+".json")
        assert sha(path)==LOCKS[key]
        meta=read(path)
        if key=="multi":
            files=meta["sources"]
            where=MROOT/"src"/"8c7cd8a7ad65f4b1"
            assert meta["seeds"]==list(SEEDS) and meta["source24"]==CONFIG["primary"]["source"]
        else:
            files=meta["files"]
            where=ROOT/"source"/meta["source"][:16]
            assert sha(where/"manifest.json")==meta["source"] and read(where/"manifest.json")==files
        assert all(sha(where/name)==digest for name,digest in files.items())
        sys.path.insert(0,str(where))
        CONFIG[key]=meta


def models(seed):
    if seed not in COLLECTION:
        app=runtime(seed)
        from train24 import load_model
        from update24 import materialize
        from lift_m import TransferM
        old,new=CONFIG["primary"],CONFIG["revision"]
        pin=CONFIG["multi"]["weights"][str(seed)]
        path=MROOT/"private/multi"/f"M_{seed}.pt"
        assert sha(path)==pin["M"] and old["weights"][f"set_{seed}.pt"]==pin["set"]
        lift=TransferM(True)
        lift.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        nets=dict(set=load_model(seed,"set",lock=old),refined=materialize(seed,"residual",lock=new))
        cfg=dict(set=old["policy"]["set"],refined=new["policy"]["residual"])
        COLLECTION[seed]=(app,nets,cfg,lift.cuda().eval().requires_grad_(False))
    return COLLECTION[seed]


def prefix(m,p,app,z):
    from world24 import Mixture
    from transfer25 import fork
    w=Mixture(m,p,app.physics,z["prob"],z["absent"])
    w.advance(64)
    old=fork(w)
    w.advance(80)
    assert not w.fault.any() and w.res.max()<=2.e-5
    return w,old


def delta(a,b):
    return (a-b).abs().flatten(1).amax(1)


def audit(order,original,second):
    from world24 import move_mass
    a,w,z,y=original
    b,w2,z2,y2=second
    d=dict(prob=delta(move_mass(a["prob"],order),b["prob"]),gap=delta(a["gaps"],b["gaps"]),
           hard=(a["absent"]!=b["absent"]).sum(1))
    for k,l,r in (("coarse",w,w2),("switch",z,z2)):
        d[k+"_x"]=delta(l.x,r.x)
        d[k+"_v"]=delta(l.v,r.v)
        d[k+"_first"]=(l.first!=r.first).sum(1)
    for k,l,r in zip(("loaded","free"),y,y2):
        d[k+"_x"]=delta(l["x"],r["x"])
        d[k+"_v"]=delta(l["v"],r["v"])
        d[k+"_first"]=(l["first"]!=r["first"]).sum(1)
        assert not r["violations"].any() and r["residual"].max()<=2.e-5
    return d


@torch.no_grad()
def study(mode,stage,offset,n,seeds):
    from compare24 import posterior,binary,existing
    from families24 import acquire
    from refine22 import SplitMesh,refine
    from world24 import relabel,Mixture
    from state_m import lift_state
    from transfer25 import lift,replay
    from score25 import actions,score,run
    phases={}
    last=clock()
    def tick(label):
        nonlocal last
        current=clock()
        phases[label]=phases.get(label,0.)+current-last
        last=current
    app=models(seeds[0])[0]
    m,rig,p,images,hidden,perm,err=acquire(app,stage,mode,offset,n)
    assert float(err.max())<=2.e-5
    order=perm[::2].repeat_interleave(2,0)
    assert (order!=torch.arange(order.size(1),device=order.device)).any(1).all()
    swapped=relabel(p,order)
    g=SplitMesh(m)
    tick("acquire")
    ref0,_=refine(g,Mixture(m,p,None,hidden["prob"],hidden["absent"]))
    del hidden
    ref0.advance(80)
    ctrl=actions(g,p)
    ref=run(g,ref0,ctrl)
    tick("reference")
    stats={}
    residual=float(err.max())
    for seed in seeds:
        app,nets,cfg,net=models(seed)
        estimates,_=posterior(app,m,rig,p,images,nets,cfg,True,True)
        if p["materials"].size(1)==2:
            estimates["old"]=binary(app,m,p,existing(app,m,rig,p,images),True)
        tick("inverse")
        for name,z in estimates.items():
            label={"set":"S","refined":"R","old":"O"}[name]
            w,short=prefix(m,p,app,z)
            tick("prefix")
            for suffix in {"S":"ME","R":"MCE","O":"M"}[label]:
                if suffix=="M":
                    fine,ledger=lift_state(net,g,p,z,w)
                elif suffix=="C":
                    fine,ledger=lift(g,w,replay(g,short))
                else:
                    fine,_=refine(g,Mixture(m,p,app.physics,z["prob"],z["absent"]))
                    fine.advance(80)
                    ledger=None
                if ledger is not None:
                    assert torch.equal(fine.first,w.first[:,g.parent]) and torch.equal(fine.live,w.live[:,g.parent])
                tick("prepare_"+suffix)
                y=run(g,fine,ctrl)
                tick("motion")
                row,r=score(g,w,ledger,fine,ref0,y,ref)
                residual=max(residual,r)
                for k,v in row.items(): stats.setdefault(label+suffix+"_"+k,[]).append(v)
                if (label,suffix)==("R","M"):
                    original=(z,w,fine,y)
                tick("measure")
        other,_=posterior(app,m,rig,swapped,images,nets,cfg,True,True)
        z=other["refined"]
        w,_=prefix(m,swapped,app,z)
        fine,_=lift_state(net,g,swapped,z,w)
        y=run(g,fine,actions(g,swapped))
        for k,v in audit(order,original,(z,w,fine,y)).items():
            stats.setdefault("rename_"+k,[]).append(v)
        residual=max(residual,*(float(q["residual"].max()) for q in y))
        del original,y,w,fine,other,estimates
        tick("renamed")
    data={k:numpy(torch.stack(v)) for k,v in stats.items()}
    assert all(v.shape==(len(seeds),2*n) and np.isfinite(v).all() for v in data.values())
    tick("host")
    info=dict(mode=mode,stage=stage,offset=offset,families=n,seeds=list(seeds),source=sha(SRC/"manifest.json"),
              residual=residual,phase=phases,pins=LOCKS,count=len(data),peak=torch.cuda.max_memory_allocated()/2**20)
    if stage=="final":
        path=ROOT/"products/transfer"/f"{mode}_{offset:04d}.npz"
        save(path,**data)
        info.update(file=path.name,sha=sha(path))
        tick("write")
    info["elapsed"]=sum(phases.values())
    info["rate"]=2*n*len(seeds)/info["elapsed"]
    info["summary"]=[mode,n,len(seeds),round(info["rate"],3)]
    return info


def run(item):
    if not CONFIG: check_sources()
    assert item["version"]==SRC.name
    if item["op"]=="bench":
        rows=[]
        for i,n in enumerate([4,16,32,64]):
            torch.cuda.reset_peak_memory_stats()
            row=study("long","inspect",8192+128*i,n,SEEDS[:1])
            rows.append(row)
            print("PILOT",row["summary"],round(row["peak"],1),flush=True)
        return dict(rows=rows,summary=[r["summary"] for r in rows])
    key,offset,n=item["mode"],item["offset"],item["n"]
    assert item["op"]=="confirm" and key in PANELS and n in (16,32,64)
    assert offset%n==0 and 0<=offset<=PANELS[key]-n
    return study(key,"final",offset,n,SEEDS)
