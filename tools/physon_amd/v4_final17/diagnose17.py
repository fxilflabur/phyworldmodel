"""Descriptive only. No new model, threshold, arm selection or decision is derived here."""
import json
from pathlib import Path
import argparse
import numpy as np
from verify17 import J,Q,design17,statistics17,cells,sha,table,read


def analyze():
    data={}
    units={}
    for i in design17.ARMS:
        n,z,layout=cells(J,i,True,design17,statistics17.splits(i))
        data[i]={p:{k:t[:,:,j].mean(1) for j,k in enumerate(n)} for p,t in z.items()}
        units[i]=layout
    assert np.array_equal(units[15],units[16])
    out=dict(note="post hoc paired family and specimen means; no decision changes",
             lock=sha(J/"lock.json"),panel=sha(J/"panel.json"),script=sha(Path(__file__)))
    for name,stage in (("joints",15),("sheet",17)):
        rows=[]
        for group,(a,b) in statistics17.splits(stage).items():
            if group=="control":
                continue
            ix=np.arange(a,b)
            for category in (-1,*np.unique(units[stage][ix]).tolist()):
                subset=ix if category<0 else ix[units[stage][ix]==category]
                info=dict(group=group,layout=int(category),n=len(subset))
                val=lambda s,p,k:data[s][p][k][subset]
                relative=lambda s,l,r,k:float(val(s,l,k).mean()/val(s,r,k).mean()-1.)
                if stage==15:
                    pair=lambda l,r,k:relative(15,l,r,k)
                    clean=val(15,"quiet_trust","active")
                    motion=val(15,"flex_trust","active")
                    aug=val(16,"aug","mse")<val(16,"field","mse")
                    improved=val(16,"aug","pos")<val(16,"field","pos")
                    rows.append(dict(**info,false_on=float(clean.mean()),true_on=float(motion.mean()),
                         any_false_on=int(sum(clean>0)),all_false_on=int(sum(clean==1.)),
                         no_update_penalty=pair("quiet_trust","quiet_off","pos"),
                         augmented_quiet=pair("quiet_aug_trust","quiet_aug_off","pos"),
                         augmented_flex=pair("flex_aug_trust","flex_aug_off","shape"),
                         shape=pair("flex_trust","flex_off","shape"),hidden=pair("flex_trust","flex_off","hidden"),
                         wins=int((val(15,"flex_trust","shape")<val(15,"flex_off","shape")).sum()),
                         material_wins=int(aug.sum()),impact_wins=int(improved.sum()),
                         impact_worse_with_better_material=int((aug&~improved).sum()),
                         augmented_beats_prior=relative(16,"aug","prior","mse"),
                         material_shift=relative(16,"aug","field","mse"),link_shift=relative(16,"aug","field","missing_mse")))
                else:
                    for m in ("X","XB"):
                        l,r=m+"_kv",m+"_LATCH"
                        x=lambda k:val(17,l,k)
                        y=lambda k:val(17,r,k)
                        before=y("old_impulse")-x("old_impulse")
                        after=y("new_impulse")-x("new_impulse")
                        assert np.allclose(before+after,y("leakage")-x("leakage"),rtol=1.e-5,atol=.0003)
                        better=x("drag255")<y("drag255")
                        over=x("lost255")>y("lost255")*1.05
                        pos=x("pos")>y("pos")*1.02
                        rows.append(dict(**info,mode=m,better=int(better.sum()),over=int(over.sum()),
                             better_over=int((better&over).sum()),better_within=int((better&~over).sum()),
                             same_case_force_support=int(((x("drag255")<=.95*y("drag255"))&~over).sum()),
                             pos_over=int(pos.sum()),p95_support_delta=float(np.quantile(x("lost255")-y("lost255"),.95)),
                             old=float(before.mean()),new=float(after.mean()),old_share=float(before.mean()/(before+after).mean()),
                             **{k:relative(17,l,r,k) for k in ("drag255","lost255","pos","healthy_force","leakage","support_cost")},
                             vs_previous_force=relative(17,l,m+"_coarse","drag255"),
                             vs_previous_support=relative(17,l,m+"_coarse","lost255")))
        out[name]=rows
    timing={}
    for t in table(J,"timing"):
        if t["group"]=="main":
            timing.setdefault(t["path"],{})[(t["seed"],t["batch"])]=float(t["seconds"])
    costs={}
    for key,prefix in (("flex_trust","sensing"),("field","sensing"),("flex_raw","sensing"),
                       ("X_LATCH","X_prefix"),("XB_LATCH","XB_prefix"),("X_kv","X_prefix"),("XB_kv","XB_prefix")):
        seconds=np.array([z+timing[prefix][index] for index,z in timing[key].items()])
        costs[key]=dict(batches=len(seconds),batch=64,median=float(np.median(seconds)),p95=float(np.quantile(seconds,.95)),
                       rate=float(64/seconds.mean()))
    out["costs"]=costs
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    d=analyze()
    f=Q/"diagnosis.json"
    if args.check:
        assert read(f)==d
    else:
        with f.open("x",encoding="utf8",newline="") as fp:
            json.dump(d,fp,indent=2,sort_keys=True,allow_nan=False)
            fp.write("\n")
    print("Post-hoc accounting",len(d["joints"]),len(d["sheet"]),sha(f))
