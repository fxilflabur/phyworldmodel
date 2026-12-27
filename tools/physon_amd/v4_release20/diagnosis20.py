"""Descriptive stratification on the completed panels. No model selection or altered verdicts."""
import argparse
from pathlib import Path
import numpy as np
import json
from verify20 import R,F,cells,sha,read,span,table
import verify_y20 as second


def analyze():
    out={"source":"post-hoc","panels":[sha(q/"panel.json") for q in (R,second.T)],"script":sha(Path(__file__))}
    motion=[]
    inferred=[]
    plates=[]
    loads=[]
    for followup in (False,True):
        phase="replication" if followup else "primary"
        get=second.cells if followup else cells
        interval=second.span if followup else span
        for part in ("ABP" if followup else "ABPV"):
            cols,data,layouts=get(part)
            def measure(method,key):
                return data[method][a:b,:,cols.index(key)].mean(1)
            groups=read((second.T if followup else R)/"lock.json")["sizes"][part]
            for g in groups:
                a,b=interval(part,g)
                if part=="A":
                    method="terminal" if followup else "online"
                    base="online" if followup else "off"
                    move=lambda k:measure("kick_"+method,k)<measure("kick_"+base,k)
                    false=measure("still_"+method,"ever")
                    position=move("pos")
                    velocity=move("vel")
                    shape=move("shape")
                    impulse=move("j_err")
                    motion.append(dict(phase=phase,group=g,n=b-a,better_shape=int(shape.sum()),
                         better_all=int((position&velocity&shape&impulse).sum()),any_false=int((false>0).sum()),
                         every_false=int((false==1.).sum()),p95_shape=float(np.quantile(measure("kick_"+method,"shape"),.95))))
                if part=="B":
                    method="joint" if followup else "field"
                    other="original" if followup else "prior"
                    better=lambda k:measure(method,k)<measure(other,k)
                    improve=better("mse")
                    links=better("missing_mse")
                    position=better("pos")
                    actions=np.stack([better(k+"_pos") for k in ("side","twist","cycle","notch")])
                    inferred.append(dict(phase=phase,group=g,n=b-a,material=int(improve.sum()),
                        topology=int(links.sum()),position=int(position.sum()),improved_all_actions=int(actions.all(0).sum()),
                        win_without_material=int((position&~improve).sum()),
                        win_without_either=int((position&~improve&~links).sum()),
                        better_material_worse_movement=int((improve&~position).sum()),
                        all_three=int((improve&links&position).sum())))
                if part=="P" and g!="low":
                    for mode in ("X","XB"):
                        first=mode+("_protected" if followup else "_new")
                        anchor=mode+"_LATCH"
                        for index in (-1,0,1,2,3):
                            mask=(layouts[a:b]==index) if index>=0 else np.ones(b-a,bool)
                            x=lambda u,k:measure(u,k)[mask]
                            criteria=lambda m:((x(m,"drag255")<=.95*x(anchor,"drag255")),
                                               (x(m,"lost255")<=1.05*x(anchor,"lost255")))
                            f,l=criteria(first)
                            oldf,oldl=criteria(mode+"_prev")
                            win=f&l
                            parent=oldf&oldl
                            plates.append(dict(phase=phase,group=g,condition=mode,layout=index,n=int(mask.sum()),
                                   baseline=int(parent.sum()),both=int(win.sum()),won=int((win&~parent).sum()),
                                   regressed=int((parent&~win).sum()),pressure_only=int((f&~l).sum()),
                                   support_only=int((l&~f).sum()),neither=int((~f&~l).sum()),
                                   **{k:float(x(first,k).mean()/x(anchor,k).mean()-1.) for k in
                                    ("drag255","lost255","support_cost","leakage","pos","kin_abs","healthy_force")}))
                if part=="V":
                    for k in ("strike","notch"):
                        t=k+"_joint"
                        initial=k+"_direct"
                        col=lambda arm,v:measure(arm,v)
                        improved=col(t,"leakage")<col(initial,"leakage")
                        cost=col(t,"support")>col(initial,"support")*1.05
                        diff={name:float((col(initial,name)-col(t,name)).mean()) for name in ("initial","earlier","later")}
                        assert np.isclose(sum(diff.values()),(col(initial,"leakage")-col(t,"leakage")).mean())
                        loads.append(dict(group=g,action=k,n=b-a,absolute=diff,better=int(improved.sum()),
                                 family_over=int(cost.sum()),both=int((improved&~cost).sum()),
                                 share_initial=diff["initial"]/sum(diff.values()) if sum(diff.values()) else None))
    out.update(motion=motion,inversion=inferred,plate=plates,volume=loads)
    costs=[]
    for root,tag,reference in ((R,"primary","new"),(second.T,"recheck","protected")):
        timing=table(root,"timing")
        for mode in ("X","XB"):
            def rows(k):
                return {(t["batch"],t["seed"]):float(t["seconds"]) for t in timing if
                    t["group"]=="main" and t["part"]=="P" and t["path"]==mode+"_"+k}
            shared=rows("prefix")
            for arm in ("LATCH","prev",reference):
                paths=[shared,rows(arm)]
                if arm=="protected" and read(root/"lock.json")["policy"]["chosen"]=="paired":
                    paths.append(rows("LATCH"))
                assert all(x.keys()==shared.keys() for x in paths)
                times=[sum(x[i] for x in paths) for i in shared]
                costs.append(dict(phase=tag,mode=mode,path=arm,batches=len(times),
                        median=float(np.median(times)),p95=float(np.quantile(times,.95)),rate=64.*len(times)/sum(times)))
    out["timings"]=costs
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=analyze()
    f=F/"diagnosis.json"
    if args.check:
        prior=read(f)
        # Aggregation can differ by tiny machine precision between NumPy versions.
        for k in ("motion","inversion","plate","volume","timings"):
            assert len(prior[k])==len(result[k])
        assert prior==result
    else:
        with f.open("x",encoding="utf8",newline="") as fp:
            json.dump(result,fp,sort_keys=True,indent=2,allow_nan=False)
            fp.write("\n")
    print("PASS post-hoc account",sha(f))
