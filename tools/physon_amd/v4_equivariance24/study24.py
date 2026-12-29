"""Calibration, pre-score locks and panel orchestration for FT24. Seeds share exact captured packets."""
from pathlib import Path
import torch
import numpy as np
from env24 import ROOT,SRC,SEEDS,read,sha,write,runtime,clock,save,numpy
from compare24 import trial,quality,assay
from train24 import load_model
from network24 import normalized
from interior19 import layout

PLAN={"base":192,"cross":192,"tie":192,"trio":256,"long":192,"quad":128,"five":96,"noise":96,
      "near":96,"twins":32,"none":32,"one":32,"irregular":64}
SELECTION=(.60,.75,.85,.925,1.,1.075,1.15,1.3,1.5)


def calibrate(variant):
    app=runtime()
    items=read(ROOT/"data/training.json")["items"]["calibration"]
    curves=[]
    thresholds=[.30,.35,.40,.45,.50,.55,.60]
    per=[]
    for seed in SEEDS:
        model=load_model(seed,variant)
        val=[]
        for row in items:
            f=ROOT/"data/calibration"/row["file"]
            assert sha(f)==row["sha"] and row["stage"]=="calibration"
            d=torch.load(f,map_location="cpu",weights_only=True)
            d={k:v.cuda() for k,v in d.items()}
            assert row["code"]==0
            m=app.app.primary.domain((6,5,5))[0]
            b,k=d["materials"].shape[:2]
            geom={key:v[None].expand(b,*v.shape) for key,v in layout(m).items()}
            use=torch.ones(b,k,dtype=torch.bool,device=m.device)
            logits,gap=model(d["signal"].float(),d["skin"],d["materials"],use,d["node"].float(),
                             d["typed"].float(),d["link"].float(),geom)
            scores=[]
            for temp in SELECTION:
                z=normalized(logits/temp,use[:,None],True)-d["prob"]
                scores.append(z.square().mean()+.5*(z@d["materials"]).square().mean())
            # Correct initial topology mistakes, not downstream labels, set the commitment threshold.
            miss=[((gap.sigmoid()>=a)!=d["absent"]).float().mean() for a in thresholds]
            val.append(torch.stack([*scores,*miss]))
        matrix=torch.stack(val).cpu().numpy()
        per.append(matrix.tolist())
        curves.append(matrix.mean(0))
    avg=np.mean(curves,axis=0)
    best=[SELECTION[int(avg[:len(SELECTION)].argmin())],thresholds[int(avg[len(SELECTION):].argmin())]]
    return dict(variant=variant,best=best,temperatures=list(SELECTION),thresholds=thresholds,per_seed=per,summary=best)


def enable_models(seed,lock=None):
    app=runtime(seed)
    models={k:load_model(seed,k,lock=lock) for k in ("set","slot")}
    return app,models


def settings(job):
    run=ROOT/"records"/job
    assert read(run/"done.json")["ok"]
    info=[read(run/f"ok-{i:04d}.json")["result"] for i in range(2)]
    return {q["variant"]:q["best"] for q in info}


def scoring(item):
    stage=item["stage"]
    panel=item["mode"]
    start,n=item["start"],item["n"]
    if stage=="confirmation":
        seal=ROOT/"private/primary.json"
        assert sha(seal)==item["lock"]
        lock=read(seal)
        assert lock["source"]==sha(SRC/"manifest.json")
        assert lock["files"]==read(SRC/"manifest.json")
        assert lock["plan"]==PLAN and start%n==0 and 0<=start<start+n<=PLAN[panel]
        policy=lock["policy"]
        seeds=SEEDS
        path=ROOT/"products"/stage
    else:
        assert stage in ("development","demo","inspect")
        policy=settings(item["tune"]) if "tune" in item else dict(set=[1.,.45],slot=[1.,.45])
        seeds=(101,) if stage!="inspect" else (101,103)
        path=ROOT/"products"/item["folder"]
        lock=None
    path.mkdir(parents=True,exist_ok=True)
    init=clock()
    entries=[enable_models(s,lock) for s in seeds]
    pre=clock()
    inputs=assay(entries[0][0],stage,panel,start,n)
    sensed=clock()
    stats=[]
    metadata=[]
    for app,models in entries:
        data,detail,examples=trial(app,inputs,models,policy,stage=="demo")
        stats.append(data)
        metadata.append(detail)
        if stage=="demo":
            from examples24 import show
            show(app,inputs,examples,path,panel,data)
    measured=clock()
    arrays={k:np.stack([s[k] for s in stats]) for k in stats[0]}
    file=path/f"{panel}_{start:04d}.npz"
    save(file,**arrays)
    result=dict(name=file.name,panel=panel,stage=stage,start=start,n=n,seeds=list(seeds),
                setup=pre-init,reference=sensed-pre,rollout=measured-sensed,save=clock()-measured,sha=sha(file),
                info=metadata,columns=sorted(arrays),lock=item.get("lock"))
    if stage!="confirmation":
        result["summary"]=quality(arrays)
    return result


@torch.no_grad()
def execute(item):
    if item["op"]=="calibrate":
        return calibrate(item["version"])
    if item["op"]=="contract":
        from contract24 import contract
        return contract(item)
    if item["op"]=="evaluate":
        return scoring(item)
    raise ValueError(item)
