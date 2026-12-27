"""After-lock numerical sensitivity only. Evaluate the original choices, never re-plan or refit."""
from pathlib import Path
import torch
from trial import W,RECORD,read,digest,save_rows,now,lock,locked,SEEDS
from analysis_shared import records
import apparatus as sim

MAIN=W.parents[1]/"records"
ARMS=("roll","goal","none","one","two","paired","point","mean","pre")
STEPS=(160,320,640)
BASE="04fe01a05beff385807a1498236ca8543d1d7dfcdcad764a314c8022fd43c25b"


def freeze():
    body=read(MAIN/"lock.json")
    assert digest(MAIN/"lock.json")==BASE
    for name in ("apparatus.py","plate.py","grip.py","trial.py"):
        assert digest(W/"src"/name)==body["program"]["src/"+name]
    inputs={p.name:digest(p) for p in (MAIN/"tables").glob("confirm*.csv.gz")}
    assert len(inputs)==8
    print(lock({},dict(main=BASE,inputs=inputs,methods=ARMS,steps=STEPS,rng=85460901,bootstrap=50000)))


def saved(split):
    inputs=read(RECORD/"lock.json")["settings"]["inputs"]
    assert all(digest(MAIN/"tables"/f)==v for f,v in inputs.items())
    keys=torch.full((256,8,len(ARMS),24),-1,dtype=torch.int64)
    prior=torch.full((256,8,len(ARMS)),float("nan"))
    count=0
    for row in records(MAIN,"j-confirm"):
        if row["split"]!=split or row["arm"] not in ARMS:continue
        loc=int(row["case"]),int(row["seed"])-101,ARMS.index(row["arm"])
        p=[int(x) for x in row["order"].split(".")]
        a=[int(x) for x in row["action"].split(".")]
        keys[loc]=torch.tensor([32*x+y for x,y in zip(p,a)])
        prior[loc]=float(row["total"])
        count+=1
    assert count==prior.numel() and torch.isfinite(prior).all() and keys.min()>=0
    code=keys+torch.arange(256)[:,None,None,None]*37*32
    unique,inverse=torch.unique(code,return_inverse=True)
    return prior.cuda(),unique.cuda(),inverse.cuda()


@torch.no_grad()
def execute(arm,seed,graph):
    assert arm=="fine" and seed in (0,1)
    cfg=locked()
    assert digest(MAIN/"lock.json")==cfg["main"]
    split=("test","both")[seed];t=now()
    n=256;m=sim.Rig(8 if seed==0 else 12)
    prior,key,inv=saved(split)
    pr,g=sim.specimens(m,split,0,n)
    state,h=sim.all_paths(m,pr)
    params,c=sim.labels(m,sim.pick(pr,torch.arange(n,device=m.device).repeat_interleave(37)),state)
    assert not c[:,2].any()
    expense=.004*(c[:,0]/.005+c[:,1]/.007)
    zone=torch.arange(4,device=m.device).repeat_interleave(6)
    goal=m.ref.new_tensor([.14,.23,.32]).repeat_interleave(2).repeat(4)
    ti=now();results=[];timing=[]
    for steps in STEPS:
        start=now();parts=[]
        for block in key.split(8192):
            origin=block//32
            y=sim.execute(m,sim.pick(pr,origin//37),tuple(v[origin] for v in state),block%32,steps=steps)
            parts.append(y)
        span=now()-start
        y=torch.cat(parts)
        use=y[inv,zone]
        early,late,own,_=use.unbind(-1)
        total=y[:,:,2].sum(1)[inv]
        loss=.2*(early-.26*goal).abs()/.07+.6*(late-goal).abs()/.24+.2*(total-.65*own)/6.
        score=(loss+expense[(key//32)[inv]]).mean(3)
        results.append(score)
        timing.append(dict(steps=steps,seconds=span,trajectories=len(key),batch=8192,rate=len(key)/span))
        print(split,steps,len(key),span,flush=True)
    error=float((prior-results[0]).abs().max())
    assert error<1.e-5,error
    values=torch.stack(results,3).cpu().tolist()
    rows=[dict(case=i,seed=s,arm=a,split=split,**{f"v{step}":v for step,v in zip(STEPS,values[i][s-101][j])})
          for i in range(n) for s in SEEDS for j,a in enumerate(ARMS)]
    return dict(**save_rows(split,rows),origin_gap=error,timing=timing,unique=len(key),decisions=inv.numel(),
                prep_s=ti-t,wall_s=now()-t,work_units=len(key)*3)


if __name__=="__main__":freeze()
