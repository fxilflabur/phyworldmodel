"""Post-acceptance matched action analysis using existing A5 and joint records only."""
import argparse, json
from pathlib import Path
import numpy as np
from analysis_shared import records,load,crossed,digest

ROOT=Path(__file__).resolve().parents[3]/"results"
OUT=ROOT/"abc_ac5_delivery"/"feedback.json"
MEASURES=("total","track","side","damage","fraction","success","hit")
MODES=("axial","bending","twisting","compression","shear")
KEYS=MEASURES+tuple("target"+str(i) for i in range(5))


def describe(line):
    base=ROOT/("abc_a5" if line=="a" else "abc_ac5")
    locked=load(base/"records"/"lock.json")
    original=load(base/"decision.json")
    sizes=locked["settings"]["panels"]
    arms=["open","roll"]
    if line=="j":arms+=["joint_open","joint","prior_mix","explicit"]
    rows={}
    for split,n in sizes.items():
        rows[split]={name:(np.full((n,8,2,20),-1,np.int8),
                     np.full((n,8,2,len(KEYS)),np.nan)) for name in arms}
    for t in records(base/"records",line+"-confirm"):
        label=t["arm"]
        if label not in arms:continue
        idx=(int(t["case"]),int(t["seed"])-101,int(t["variant"]))
        actions,cost=rows[t["split"]][label]
        assert actions[idx][0]==-1
        actions[idx]=[int(x) for x in t["actions"].split(".")]
        cost[idx]=[float(t[k]) for k in KEYS]
    out={}
    for split,items in rows.items():
        primary=split in ("test","both")
        base_summaries=original["panels"][split]["table"]
        for tag,(act,x) in items.items():
            assert act.min()>=0 and act.max()<18 and np.isfinite(x).all()
            assert abs(base_summaries[tag]["total"]-x[...,0].mean())<1.e-8
        def paired(x):
            a=x.mean(2)
            if primary:return crossed(a,seed=locked["settings"]["rng"]+83)
            return dict(delta=float(a.mean()))
        def contrast(a,b,keep_first=False):
            future,x=items[a];past,y=items[b]
            changed=future!=past
            switches=(future//3)!=(past//3)
            m=np.bincount((3*(past%3)+future%3).ravel(),minlength=9).reshape(3,3)
            z=x-y
            fixed=~changed.any(axis=-1)
            assert np.max(np.abs(z[fixed]),initial=0.)<2.e-6
            assert abs(z[...,0].mean()-z[...,1:4].sum(-1).mean())<1.e-6
            if keep_first:assert not switches.any()
            assert int(changed.sum())==int(m.sum()-np.trace(m))+int((switches&(past%3==future%3)).sum())
            bygoal={}
            for j,goal in enumerate(MODES):
                blocks=changed[...,j*4:j*4+4]
                delta=z[...,len(MEASURES)+j]
                assert np.max(np.abs(delta[~blocks.any(-1)]),initial=0.)<2.e-6
                bygoal[goal]=dict(mean=float(delta.mean()),changed=float(blocks.mean()))
            assert abs(np.mean([g["mean"] for g in bygoal.values()])-z[...,0].mean())<1.e-6
            avg=z[...,0].mean((1,2))
            count=int(changed.sum())
            ratio=float(z[...,0].sum()*20/count) if count else None
            return dict(first_changes=int(switches.sum()),changed=count,opportunities=int(changed.size),
                        share_changed=float(changed.mean()),share_first=float(switches.mean()),
                        matrix=m.tolist(),per_changed=ratio,by_goal=bygoal,
                        family_better=int((avg < -1.e-7).sum()),family_worse=int((avg>1.e-7).sum()),
                        breakdown={k:float(z[...,i].mean()) for i,k in enumerate(MEASURES)},
                        total=paired(z[...,0]))
        data={"single_update":contrast("roll","open",True)}
        if line=="j":
            data.update(mixed_update=contrast("joint","joint_open",True),
                        initial=contrast("joint_open","open"),final=contrast("joint","roll"),
                        evidence=contrast("joint","prior_mix"),learned=contrast("joint","explicit"))
            def q(name):return items[name][1][...,0]
            interaction=(q("joint")-q("joint_open"))-(q("roll")-q("open"))
            assert abs(data["final"]["total"]["delta"]-data["initial"]["total"]["delta"]-interaction.mean())<1.e-8
            data["update_interaction"]=paired(interaction)
        out[split]=data
    return dict(decision=digest(base/"decision.json"),panels=out)


def check(actual,expected):
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys()
        for name,val in actual.items():check(val,expected[name])
    elif isinstance(actual,float):assert abs(actual-expected)<1.e-9
    else:assert actual==expected


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    value=dict(secondary_only=True,labels=["coast","brake","augment"],a=describe("a"),j=describe("j"))
    if not args.check:
        with OUT.open("x",encoding="utf8",newline="\n") as f:
            json.dump(value,f,sort_keys=True,allow_nan=False,indent=2)
            f.write("\n")
    check(value,load(OUT))
    print("Matched individual commands and aggregate paired costs verified for both independent studies.")
