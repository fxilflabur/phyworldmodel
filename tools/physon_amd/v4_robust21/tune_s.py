"""Fixed camera threshold and mixture selected from calibration observations only."""
import torch,numpy as np
from parent_s import WORK,RECEIPT,ROOT,runtime,SEEDS,write,read,solid,timed


def evaluate_alarm(summary,scores,thresholds):
    x,times=summary
    from stream21 import emit
    from recheck21 import paired
    results=[]
    for grid in thresholds.split(32):
        _,repeat=emit(x,scores[None],grid[:,None,None])
        q=paired(repeat,times,x)
        results.append(torch.stack((q["second"][:,2::4].mean(1),q["both"][:,2::4].mean(1),
                                 q["repeat"][:,1::4].mean(1),q["repeat"][:,3::4].mean(1)),1))
    return torch.cat(results).cpu().numpy()


def tune_mix(models):
    from guard_s import measure
    from stream21 import probability
    source=read(WORK/"calibrate/manifest.json")
    data={"base":[],"noise":[]}
    from parent_s import sha
    for row in source["items"]:
        f=WORK/"calibrate"/row["name"]
        assert row["sha"]==sha(f)
        chunk=torch.load(f,map_location="cpu",weights_only=True)
        data[row["condition"]].append(chunk)
    buckets={}
    for k,items in data.items():
        x=torch.cat([d["signal"] for d in items]).float().cuda()
        small=x[:,:,:6].clone()
        small[...,18]=((x[...,18]>0).sum(2)>=6)[:,:,None].float()
        times=torch.cat([d["times"] for d in items]).cuda()
        p=[]
        for old,new in models:
            pair=torch.cat([torch.stack((probability(old(u)[0]),probability(new(u)[0])),2) for u in x.split(64)])
            p.append(pair)
        prob=torch.cat(p)
        buckets[k]=((small.repeat(len(models),1,1,1),times.repeat(len(models),1)),
                    prob[:,:,0],prob[:,:,1],measure(x).repeat(len(models),1))
    old_cut=read(ROOT/"records/controls_repeat/repeat.json")["learned"][0]
    grid=torch.cat((torch.linspace(.15,.99,169,device="cuda"),x.new_tensor([old_cut])))
    base={}
    for k,(summ,old,new,qual) in buckets.items():
        base[k]=evaluate_alarm(summ,old,grid[-1:])[0]
        print("INPUT",k,"quality",qual.mean().item(),"prior",base[k].tolist(),flush=True)
    keep=[]
    with_threshold=[(a,0.) for a in (0.,.25,.50,.75,1.)]
    with_threshold.extend((a,t) for a in (0.,.35) for t in (.12,.18,.24,.30,.36))
    for blend,rho in with_threshold:
        score={}
        for k,(summ,old,new,qual) in buckets.items():
            mix=torch.where(qual<rho,1.,float(blend))
            score[k]=evaluate_alarm(summ,old+(new-old)*mix,grid)
        a,b=score["base"],score["noise"]
        value=b[:,0]+.2*b[:,1]+.1*a[:,0]-.28*(a[:,2]+b[:,2])-.15*(a[:,3]+b[:,3])
        penalty=8.*np.maximum(0.,np.maximum(a[:,2],b[:,2])-.075)
        penalty+=8.*np.maximum(0.,np.maximum(a[:,3],b[:,3])-.075)
        penalty+=5.*np.maximum(0.,base["base"][0]-.035-a[:,0])
        objective=value-penalty
        j=int(objective.argmax())
        keep.append(dict(option=[float(grid[j]),blend,rho],value=float(objective[j]),penalty=float(penalty[j]),
                    clean=a[j].tolist(),noise=b[j].tolist()))
    choice=max(keep,key=lambda r:r["value"])
    return dict(option=choice["option"],choice=choice,trials=keep,base={k:v.tolist() for k,v in base.items()})


def tune_registration(app):
    from sense_s import capture,init
    from guard_s import residual_pixels
    trials=[]
    variants=("base","noise","glitch","random")
    vectors={}
    for condition in variants:
        visible,_,_,changes=capture(app,"calibrate",condition,768,16)
        m,rig,_,_,images=visible
        p,z=init(app,visible)
        w=m.world(p,solid(app),z["material"],z["absent"])
        errors=[]
        for im in images:
            w.advance(im.step)
            errors.append(residual_pixels(rig,w.x,im).abs().amax(2))
        vectors[condition]=(torch.stack(errors,1),changes)
    for limit in (1.25,1.1,1.4,.90,1.60,1.75):
        scores=[]
        for condition in variants:
            err,shift=vectors[condition]
            fired=err>=limit
            recall=float((fired&shift).sum()/shift.sum().clamp_min(1))
            false=float((fired&~shift).flatten(1).any(1).float().mean())
            scores.append([recall,false])
        metric=sum(a-2.*b for a,b in scores)
        trials.append(dict(limit=limit,metric=metric,panels=scores))
    choice=max(trials,key=lambda r:r["metric"])
    return dict(guard=["register",choice["limit"]],panels=list(variants),registration=trials)


@torch.no_grad()
def tune():
    with timed("load"):
        app=runtime()
        from learn_s import adapted
        from weights import trained
        models=[(trained("repeat",s),adapted(s)) for s in SEEDS]
    with timed("thresholds",2048*8):
        conf=tune_mix(models)
    with timed("registration",4*128):
        conf.update(tune_registration(app))
        conf.update(gain=.50)
        write(RECEIPT/"policy.json",conf)
        print("SELECT",conf["choice"],conf["guard"],flush=True)
    from sense_s import capture
    from compare_s import evaluate
    for j,cond in enumerate(("base","noise","glitch","random","blank")):
        with timed("smoke",64,panel=cond):
            acquired=capture(app,"example",cond,j*8,8)
            data,info=evaluate(app,*models[0],conf,acquired)
            avg={k:v.mean(0).tolist() for k,v in data.items()}
            write(RECEIPT/f"{cond}.json",dict(avg=avg,info=info))
            print("CHECK",cond,avg["old_any"][0],avg["new_any"][0],avg["old_second"][2],avg["new_second"][2],flush=True)


if __name__=="__main__":
    tune()
