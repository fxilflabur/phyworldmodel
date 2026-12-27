"""Exact Shapley attribution from the full intervention lattice. Positive contribution lowers error."""
import math
import numpy as np
from analysis_shared import records,details,load,crossed

SIZES={"test":256,"place":128,"low":64}
AXES=("T","N","P","K")
MEASURES=("vel","ke","pos","internal_impulse","force")


def collect(path):
    cubes={};seen={s:np.zeros((17,n,8,2),bool) for s,n in SIZES.items()}
    for r in records(path,"b-confirm"):
        lab=r["split"];n=SIZES[lab]
        if lab not in cubes:
            cubes[lab]={k:np.empty((17,n,8,2),np.float64) for k in r if k not in
                        ("arm","split","origin","offset","case","load","seed")}
        a=16 if r["arm"]=="ft2" else int(r["arm"][1:])
        i=(a,int(r["case"]),int(r["seed"])-101,("19","32").index(r["origin"]))
        assert not seen[lab][i]
        seen[lab][i]=True
        for key,v in cubes[lab].items():v[i]=float(r[key])
    for k,box in cubes.items():
        assert seen[k].all() and all(np.isfinite(x).all() for x in box.values())
        for a in range(16):
            for key in ("tp","fp","fn"):
                assert np.array_equal(box[key][a],box[key][a%8])
            if a&1:assert not box["time_abs"][a].any()
            if a&2:assert not box["fn"][a].any()
            if a&4:assert not box["fp"][a].any()
        assert np.max(box["work_gap"])<2.e-6 and np.max(box["potential_gap"])<2.e-6
    return cubes


def split_effect(x):
    out={}
    for i,axis in enumerate(AXES):
        bit=1<<i
        terms=[]
        for m in range(16):
            if m&bit:continue
            d=m.bit_count()
            weight=math.factorial(d)*math.factorial(3-d)/24.
            terms.append(weight*(x[m]-x[m+bit]))
        out[axis]=sum(terms)
    assert np.allclose(sum(out.values()),x[0]-x[15],rtol=1.e-10,atol=1.e-12)
    return out


def summarize(cube,origin,rng):
    q={k:(v if origin=="all" else v[...,0:1] if origin=="19" else v[...,1:]) for k,v in cube.items()}
    table={}
    for i in range(17):
        x={k:t[i] for k,t in q.items()}
        summary={k:float(v.mean()) for k,v in x.items() if not k.startswith(("near","far"))}
        t,f,n=[x[k].sum((0,2)) for k in ("tp","fp","fn")]
        for k,v in zip(("tp","fp","fn"),(t,f,n)):summary[k]=int(v.sum())
        for name,num,den in (("f1",2*t,2*t+f+n),("recall",t,t+n),("precision",t,t+f)):
            summary[name]=float((num/den).mean()) if den.min()>0 else None
        summary["timing_mae"]=float(x["time_abs"].sum()/t.sum()) if t.sum() else None
        for zone in ("near4","near16","far16"):
            tag=zone+"_"
            valid=x[tag+"valid"]>0
            summary[tag+"count"]=int(valid[:,0].sum())
            for k in ("cos","v","imp","ke","speed"):
                ok=x[tag+"angles"]>0 if k=="cos" else valid
                summary[tag+k]=float(x[tag+k][ok].mean()) if ok.any() else None
        for k in ("near_force","near_internal"):
            ok=x["has_event"]>0
            summary[k]=float(x[k][ok].mean()) if ok.any() else None
        table["ft2" if i==16 else f"d{i:02}"]=summary
    effects={}
    for tag in MEASURES:
        x=q[tag].mean(3)
        norm=float(x[0].mean())
        parts=split_effect(x)
        def contrast(a,n=1):
            result=crossed(a,n,rng) if tag in ("vel","ke") and origin=="all" else dict(delta=float(a.mean()))
            result["fraction"]=result["delta"]/norm if norm else None
            return result
        each={a:contrast(v,4) for a,v in parts.items()}
        for i,axis in enumerate(AXES):
            each[axis]["alone"]=float((x[0]-x[1<<i]).mean())
            each[axis]["last"]=float((x[15-(1<<i)]-x[15]).mean())
        intx={a:float((x[8]-x[8+(1<<i)]-x[0]+x[1<<i]).mean()) for i,a in enumerate(AXES[:3])}
        effects[tag]=dict(contributors=each,total=contrast(x[0]-x[15]),events=contrast(x[0]-x[7]),
                          stiffness=contrast(x[0]-x[8]),interaction=contrast(x[8]-x[15]-x[0]+x[7]),
                          interaction_alone=intx)
    return dict(table=table,effects=effects)


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    cubes=collect(path)
    assert len(list(details(path,"b-confirm")))==56
    assert all(i["verified"] and not i["violations"] for i in details(path,"b-confirm"))
    panels={s:{o:summarize(z,o,cfg["rng"]) for o in ("all","19","32")} for s,z in cubes.items()}
    vel=panels["test"]["all"]["effects"]["vel"]
    checks={a:v["fraction"]>=.05 and v["higher_seeds"]>=6 and v["corrected_lo"]>0
            for a,v in vel["contributors"].items()}
    top=max(AXES,key=lambda a:vel["contributors"][a]["delta"])
    return dict(accepted=any(checks.values()),checks=checks,largest=top,panels=panels,diagnostic_only=True,
                work_gap=max(float(q["work_gap"].max()) for q in cubes.values()),
                potential_gap=max(float(q["potential_gap"].max()) for q in cubes.values()))
