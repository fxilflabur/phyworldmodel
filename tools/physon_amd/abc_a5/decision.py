"""Statistical units are families. Every action, both interiors and all goals stay paired."""
import csv,gzip
import numpy as np
from analysis_shared import grid,crossed,records,details,digest,load


def action_metrics(path,stage,cfg):
    # A compact numerical array avoids keeping a dictionary per world/action pair.
    shape=cfg["panels"];fields=("x","v","shape","kinetic","impulse","extent","live","missing","premature","tp","fp","fn")
    modes=["point","prior","swap","reset"]+(["weak","strong"] if stage=="j" else [])
    actions=cfg["keys"]
    storage={s:np.full((len(modes),n,8,2,6,len(fields)),np.nan) for s,n in shape.items()}
    for item in details(path,stage+"-confirm"):
        source=item["fork"];f=path/"tables"/source["table"]
        assert digest(f)==source["sha"]
        count=0
        with gzip.open(f,"rt",encoding="utf8") as stream:
            reader=csv.reader(stream)
            cols=next(reader)
            sel=[cols.index(name) for name in fields]
            assert cols[:6]==["arm","split","seed","case","variant","action"]
            for line in reader:
                k,s,t,i,j,action=line[:6]
                idx=modes.index(k),int(i),int(t)-101,int(j),actions.index(action)
                vals=[float(line[ix]) for ix in sel]
                assert np.isnan(storage[s][idx][0])
                storage[s][idx]=vals
                count+=1
        assert count==source["rows"]
    result={}
    for panel,z in storage.items():
        assert np.isfinite(z).all()
        def summary(indices):
            block=z[:,:,:,:,indices,:]
            agg=block.mean((3,4))
            stats={}
            for j,m in enumerate(modes):
                row={f:float(agg[j,:,:,i].mean()) for i,f in enumerate(fields[:-3])}
                tp,fp,fn=block[j,...,-3:].sum((0,2,3)).T
                den=2*tp+fp+fn
                row.update(tp=int(tp.sum()),fp=int(fp.sum()),fn=int(fn.sum()),
                           f1=float((2*tp/den).mean()) if den.min()>0 else None)
                stats[m]=row
            return stats,agg
        info,x=summary(list(range(6)))
        by={k:summary([i])[0] for i,k in enumerate(actions)}
        novel,held=summary([4,5])
        comparisons={}
        for name,mat in (("all",x),("unseen",held)):
            for ctrl in ("prior","swap","reset"):
                a,b=mat[0,:,:,0],mat[modes.index(ctrl),:,:,0]
                paired=crossed(a-b,4,seed=cfg["rng"]) if panel in ("test","both") else dict(delta=float((a-b).mean()))
                paired.update(relative=float(a.mean()/b.mean()-1.))
                comparisons[name+"_"+ctrl]=paired
        result[panel]=dict(table=info,by_action=by,unseen=novel,tests=comparisons)
    return result


def evaluate(path):
    meta=load(path/"lock.json");cfg=meta["settings"];stage=meta["stage"]
    panel_sizes=cfg["panels"];method=cfg["selected"]
    joint=stage=="j"
    cases=list(records(path,stage+"-confirm"))
    assert len(cases)==sum(panel_sizes.values())*8*2*len(cfg["models"])
    assert len({(r["case"],r["seed"],r["split"],r["arm"],r["variant"]) for r in cases})==len(cases)
    prediction=action_metrics(path,stage,cfg)
    out={};checks={}
    for split,n in panel_sizes.items():
        panel=[r for r in cases if r["split"]==split]
        table={};values={};orders={}
        for tag in cfg["models"]:
            g=sorted((r for r in panel if r["arm"]==tag),key=lambda r:(int(r["seed"]),int(r["case"]),int(r["variant"])))
            vals=grid(g,"total",n,2);values[tag]=vals
            summary={k:float(np.mean([float(r[k]) for r in g])) for k in g[0] if k not in
                    ("arm","seed","split","case","variant","actions") and (k not in ("seen","held","held_direct") or tag==method)}
            assert abs(summary["total"]-summary["track"]-summary["side"]-summary["damage"])<2.e-6
            assert abs(summary["total"]-summary["best"]-summary["regret"])<2.e-6
            if tag!="random":
                act=np.array([[int(x) for x in r["actions"].split(".")] for r in g])
                assert act.shape==(16*n,20) and ((act>=0)&(act<18)).all()
                orders[tag]=act
                summary["mix"]=(np.bincount(act.ravel(),minlength=18)/act.size).tolist()
            summary["p95"]=float(np.quantile(vals.mean(1),.95))
            table[tag]=summary
        for mode in ("roll","muted","wrong"):
            assert np.array_equal(orders[mode]//3,orders["open"]//3)
        if joint:
            for mode in ("joint","joint_muted","joint_wrong"):
                assert np.array_equal(orders[mode]//3,orders["joint_open"]//3)
        floor=table[method]["best"]
        tests={}
        for ctrl,y in values.items():
            if ctrl==method:continue
            x=values[method]
            main=ctrl in cfg["controls"]
            q=crossed(x-y,4 if main else 1,seed=cfg["rng"]) if split in ("test","both") else dict(delta=float((x-y).mean()))
            q.update(relative=float(x.mean()/y.mean()-1.),headroom=float(1.-floor/y.mean()),
                     share=float((y.mean()-x.mean())/(y.mean()-floor)) if y.mean()>floor else None)
            tests[ctrl]=q
            if main and split in ("test","both"):
                checks[split+"_"+ctrl]=bool(q["share"] is not None and q["share"]>=.05 and q["corrected_hi"]<0 and q["lower_seeds"]>=6)
        out[split]=dict(table=table,contrasts=tests,physics=prediction[split])
    transfer={}
    for split in ("test","both"):
        for k in ("prior","swap"):
            x=prediction[split]["tests"]["unseen_"+k]
            transfer[split+"_"+k]=x["corrected_hi"]<0 and x["lower_seeds"]>=6
    samples=next(q["demo"] for q in details(path,stage+"-confirm") if q["demo"])
    return dict(accepted=all(checks.values()),checks=checks,transfer=transfer,transfer_pass=all(transfer.values()),
                selected=method,panels=out,demo=samples)
