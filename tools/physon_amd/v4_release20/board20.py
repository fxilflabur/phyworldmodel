"""Build the Git-only evidence board and the separate offline 3-D replay from measured arrays."""
from pathlib import Path
from base64 import b64encode
import json
import hashlib
import csv
import argparse
import numpy as np
from verify20 import R,P,SRC,TOP,table,cells,span,read,sha
T=TOP/'results/amd_v04_confirm20'


def raw(f):
    with np.load(f,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def enc(x):
    return b64encode(x.tobytes()).decode("ascii")


def binary(x,scale):
    d=np.rint(np.asarray(x)*scale)
    assert np.isfinite(d).all() and abs(d).max()<32768
    return enc(d.astype("<i2"))


def decimal(z,precision=6):
    return np.asarray(z,dtype=np.float64).round(precision).tolist()


def comparison(repeat=False):
    if repeat:
        from verify_y20 import cells as source,span as subset
    else:
        source,subset=cells,span
    root=T if repeat else R
    stats={}
    cols="""pos vel shape hidden f1 future_f1 j_err ever immediate by_two early found delay_detected
    mse missing_mse covered missing_f1 strike_pos side_pos twist_pos cycle_pos notch_pos
    leakage support initial earlier later over joint_rate joint_n over_n lost255 drag255 support_cost
    healthy_force kin_abs full_integral n""".split()
    for part in ("ABP" if repeat else "ABPV"):
        rows={}
        for row in table(root,"metrics_"+part):
            data={k:(round(float(row[k]),9) if row[k] else None) for k in cols if k in row}
            rows.setdefault(row["group"],{})[row["path"]]=data
        stats[part]=rows
    # One marker per specimen, eight seeds averaged before thresholding.
    labels,values,ids=source("P")
    sheet={}
    for group in ("main","stress"):
        i,j=subset("P",group)
        sheet[group]={}
        for mode in ("X","XB"):
            for policy in (("prev","first","alternate","protected") if repeat else ("prev","new")):
                key=mode+"_"+policy
                field=lambda name,col:values[name][i:j,:,labels.index(col)].mean(1)
                fc=field(mode+"_LATCH","drag255")
                sc=field(mode+"_LATCH","lost255")
                f=field(key,"drag255")
                s=field(key,"lost255")
                delta=np.stack((100.*(1.-f/fc.clip(1.e-9)),100.*(s/sc.clip(1.e-9)-1.),ids[i:j],
                                ((f<=.95*fc)&(s<=1.05*sc)).astype(int),f,fc,s,sc),1)
                assert np.isfinite(delta).all()
                assert int(delta[:,3].sum())==stats["P"][group][key]["joint_n"]
                sheet[group][key]=decimal(delta,5)
    return dict(records=stats,scatter=sheet,checks=table(root,"gates"),report=read(root/"tables/summary.json"))


def track(y,t,bound):
    x=y["x"][0].astype(np.float64)
    z=t["x"][0].astype(np.float64)
    def center(x):
        a=x[:,:bound]
        return a-a.mean(1,keepdims=True)
    a,b=map(center,(x,z))
    u,_,v=np.linalg.svd(a.transpose(0,2,1)@b)
    u[:,:,-1]*=np.sign(np.linalg.det(u@v))[:,None]
    residual=np.linalg.norm(a@(u@v)-b,axis=2)
    return dict(x=binary(x,2700),shape=decimal(residual.mean(1)),pos=decimal(np.linalg.norm(x-z,axis=2).mean(1)),
         error=binary(residual.clip(0.,1.),29000),first=y["first"][0].astype(int).tolist(),
         gate=decimal(y["monitor"][0]) if "monitor" in y else None,
         impulse=float(y["impulse"][0]),hit=int(y["hit"][0]))


def charge(y,t):
    region=y["axis_b"]<int(y["body"])
    force=y["pair"][0][:,region].astype(float)
    loss=y["loss"][0][:,region].astype(float)
    k=t["first"][0][region]
    a=np.arange(160)[:,None]
    live=k>a
    first=(force*(k==0)).sum(1)
    old=(force*((k>0)&(k<=96)&~live)).sum(1)
    late=(force*((k>96)&~live)).sum(1)
    error=force*(~live)
    harm=loss*live
    eligible=np.where(region)[0]
    def strongest(z):
        return [eligible[np.argsort(-row,kind="stable")[:min(30,int((row>1.e-5).sum()))]].tolist() for row in z[96:]]
    return dict(missing=decimal(first[96:]),earlier=decimal(old[96:]),later=decimal(late[96:]),
             lost=decimal(harm[96:].sum(1)),drag=decimal(error[96:].sum(1)),
             pulse=decimal(np.cumsum(error[96:].sum(1))*.01),bad=strongest(error),weak=strongest(harm))


def axes(y):
    a,b=y["axis_a"],y["axis_b"]
    x=y["x"][0,0]
    ids=np.where(np.linalg.norm(x[a]-x[b],axis=1)<1.12)[0]
    return dict(a=a.tolist(),b=b.tolist(),wire=ids.tolist())


def collect(home):
    paths=read(P/"examples.json")["files"]
    assert all(sha(home/"replays"/k)==h for k,h in paths.items())
    root=home/"physon-transfer"
    sample=root/"sample20"
    asset=lambda k:raw(home/"replays"/(k+".npz"))
    info={}
    for name in ("still","kick"):
        label="motion_"+name+"_"
        ref=asset(label+"truth")
        system=asset(label+"online")
        runs={mode:track(asset(label+mode),ref,150) for mode in ("off","always","fixed","online")}
        captures=[]
        for i in (8,20,32,44,56,68,80,96):
            f=sample/"motion"/name/f"camera_{i:03d}.npz"
            assert sha(f)==read(P/"package.json")["meta"]["files"][f.relative_to(root).as_posix()]
            x=raw(f)
            captures.append(dict(rgb=enc(x["rgb"][0]),depth=enc(x["depth"][0].astype("<u2"))))
        info[name]=dict(ref=track(ref,ref,150),runs=runs,shots=captures,bound=150,n=186,
            event=int(ref["shock"][0,0]),mix=decimal(system["mixture"][0]),**axes(system))
    shapes={}
    for name in ("normal","long"):
        state=asset(name+"_state")
        tag=str(state["digest"])
        core=state["ids"]
        material=state["shell"][0].astype(float)
        material[core]=state["material"][0]
        kinds={}
        for task in ("strike","side","twist","cycle","notch"):
            label=name+"_"+task+"_"
            t=asset(label+"truth")
            a,b=asset(label+"direct"),asset(label+"guarded")
            assert str(a["parent_digest"])==str(b["parent_digest"])==tag
            bound=int(a["body"])
            assert np.isin(core,a["source"]).all()
            coord=material.copy()
            coord[core]=t["field"][0]
            kinds[task]=dict(ref=track(t,t,bound),direct=track(a,t,bound),guarded=track(b,t,bound),
                  directForces=charge(a,t),guardedForces=charge(b,t),bound=bound,n=len(a["source"]),
                  mix=decimal(material[a["source"]]),real=decimal(coord[a["source"]]),
                  inside=np.where(np.isin(a["source"],core))[0].tolist(),**axes(a))
        shapes[name]=dict(tag=tag,shape=state["shape"].tolist(),n=len(core),edges=len(state["a"]),
                          absent=int(state["absent"].sum()),actions=kinds)
    return dict(motion=info,geometry=shapes)


def secondary(home):
    out=home/"late"
    final=home/"physon-followup"
    f=TOP/"results/amd_v04_release20"
    assert all(sha(out/k)==h for k,h in read(f/"examples.json")["files"].items())
    check=read(f/"package.json")["meta"]["files"]
    motion={}
    for name in ("late","still"):
        t=raw(out/(name+"_reference.npz"))
        y=raw(out/(name+"_terminal.npz"))
        images=[]
        for time in (8,20,32,44,56,68,80,96):
            path=final/"example"/name/f"camera_{time:03d}.npz"
            assert sha(path)==check[path.relative_to(final).as_posix()]
            x=raw(path)
            images.append(dict(rgb=enc(x["rgb"][0]),depth=enc(x["depth"][0].astype("<u2"))))
        old=raw(out/(name+"_online.npz"))
        motion[name]=dict(ref=track(t,t,150),runs=dict(terminal=track(y,t,150),online=track(old,t,150)),
                 shots=images,bound=150,n=186,mix=decimal(y["mixture"][0]),event=int(t["event"]),
                 confidence=float(y["terminal"][0,0]),opened=int(y["terminal"][0,1]),**axes(y))
    geometry={}
    for tag in ("normal","long"):
        z=raw(out/(tag+"_state.npz"))
        material=z["shell"][0].astype(float)
        material[z["ids"]]=z["material"][0]
        actions={}
        for task in ("strike","side","twist","cycle","notch"):
            t=raw(home/"replays"/(tag+"_"+task+"_truth.npz"))
            y=raw(out/(tag+"_"+task+".npz"))
            assert str(y["parent_digest"])==str(z["digest"])
            actions[task]=dict(direct=track(y,t,int(y["body"])),mix=decimal(material[y["source"]]))
        geometry[tag]=dict(tag=str(z["digest"]),actions=actions,n=len(z["ids"]),edges=len(z["a"]))
    return dict(motion=motion,geometry=geometry)


def build(home=None):
    contents=comparison()
    contents["followup"]=comparison(True)
    contents["replay"]=collect(home) if home else None
    contents["secondary"]=secondary(home) if home else None
    template=(SRC/"lab20.html").read_text(encoding="utf8")
    return template.replace("__EVIDENCE__",json.dumps(contents,separators=(",",":"),allow_nan=False)).encode("utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    for root,f in ([(None,TOP/"docs/FT18-20-review.html")]+
                   ([(args.archive,args.archive/"FT18-20-lab.html")] if args.archive else [])):
        html=build(root)
        if args.check:
            assert f.read_bytes()==html,f
        else:
            f.write_bytes(html)
        print(f.name,len(html),sha(f))
