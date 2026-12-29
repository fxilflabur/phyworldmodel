"""Recompute energy closure, geometry diagnostics and paired second-hit counts, without a GPU."""
import argparse
from pathlib import Path
import numpy as np
from panels import RESULT,sha,read,put

ORIGINAL="92c4b1afc9c36558b62ecd599dfb261287e2e02b32babac517c3446917b12cb7"


def table(z,j):
    return {str(k):z["log"][:,j,i] for i,k in enumerate(z["names"])}


def columns(x,anchor):
    return np.array(x[:245]-anchor[:245])


def modes(a,b,x,v,live,anchor,free):
    # Linear map from small nodal velocities to rates of change of *live* link lengths.
    # Fixed rows are removed. This is geometric, not the full tangent stiffness of the network.
    sel=(b<245)&live
    i,j=a[sel],b[sel]
    d=x[j]-x[i]
    u=d/np.linalg.norm(d,axis=1)[:,None]
    R=np.zeros((len(i),245,3))
    R[np.arange(len(i)),i]=-u
    R[np.arange(len(i)),j]=u
    R=R[:,free].reshape(len(i),-1)
    values,directions=np.linalg.eigh(R.T@R)
    vel=v[:245][free].flatten()
    den=float(vel@vel)
    weight=float((vel@directions[:,0])**2/den) if den>1.e-20 else None
    degree=np.bincount(np.r_[i,j],minlength=245)
    speed=np.linalg.norm(v[:245],axis=1)
    top=speed.argsort()[-5:][::-1]
    chosen=[dict(site=int(k),velocity=float(speed[k]),degree=int(degree[k]),location=anchor[k].tolist()) for k in top]
    return dict(eigenvalues=values[:8].tolist(),motion_fraction=weight,top=chosen,
                top5_fraction=float(np.sum(speed[top]**2)/den) if den>1.e-20 else None,
                linear_rate=float(np.sum((R@vel)**2)/den) if den>1.e-20 else None)


def inspect(folder,raw):
    assert sha(raw)==ORIGINAL
    z=dict(np.load(raw,allow_pickle=False))
    a,b,anchor=[z[k] for k in ("a","b","x")]
    ref=anchor[0]
    region=b<245
    free=np.abs(ref[:245,:2]).max(1)<2.9
    assert free.sum()==125
    old=(z["first"][region]<=160)
    assert old.sum()==8 and (z["first"][region]<=300).sum()==151
    assert (z["impulse"][159:300]==z["impulse"][159]).all()
    out=dict(original=ORIGINAL,onset=int(z["hit"][0]),n=245,nfree=125,links=int(region.sum()),
             energy0=float(.5*float(np.float32(1.18))*np.sum(z["v"][160,:245]**2)),
             unloaded={},refinement={},geometry={},branches=[],confirm={})
    refmask=None
    for factor in (1,2,4):
        f=folder/f"glass{factor}.npz"
        h=read(f.with_suffix(".json"))
        d=dict(np.load(f,allow_pickle=False))
        assert h["factor"]==factor and h["end"]==10000 and h["source"]==ORIGINAL
        assert h["graph_exact"]==8 and d["log"].shape==(9840,len(h["cases"]),20)
        assert np.isfinite(d["log"]).all() and np.isfinite(d["x"]).all()
        for i,info in enumerate(h["cases"]):
            q=table(d,i)
            name=info["mode"]
            assert name==str(d["modes"][i])
            assert all(not q[k].any() for k in ("anchor_shift","invalid","dead_force"))
            assert q["peak_power_defect"].max()<1.e-8
            assert np.all(q["new_breaks"].cumsum()+(0 if name=="rest" else 8)==q["breaks"])
            assert int(((~d["live"][i])&region).sum())==int(q["breaks"][-1])
            mechanical=q["kinetic"]+q["elastic"]
            initial=float(d["log"][0,i,0]+d["log"][0,i,1]-q["dk"][0]-q["external"][0]+q["viscous"][0]+q["fracture"][0]-q["defect"][0])
            assert abs(initial-h["initial"][i])<1.e-8
            integrated=np.cumsum(q["dk"]+q["external"]-q["viscous"]-q["fracture"]+q["defect"])
            closure=float(np.max(np.abs(mechanical-initial-integrated)))
            assert closure<1.e-7
            if factor==1:
                out["unloaded"][name]=dict(initial=initial,end=int(q["breaks"][-1]),
                      settled=info["settled"],detached=info["detached"],speed=info["speed"],
                      last_E=float(mechanical[-1]),drift=info["drift"],force=info["force"],
                      external=float(q["external"].sum()),rolling_defect=float(abs(q["defect"].cumsum()).max()),
                      dk=float(q["dk"].sum()),closure=closure)
                if name in ("release","rest","fixed_k","free","no_more_breaks","double_viscosity"):
                    out["geometry"][name]=modes(a,b,d["x"][i],d["v"][i],d["live"][i],ref,free)
        q=table(d,0)
        first=d["first"][0]
        current=d["live"][0]&region
        if refmask is None:
            refmask=current
            out["geometry"]["same_geometry_all_live"]=modes(a,b,d["x"][0],d["v"][0],np.ones_like(current),ref,free)
            out["geometry"]["reference_shape_with_damage"]=modes(a,b,ref,np.zeros_like(ref),current,ref,free)
            out["early_error"]=float(np.max(np.abs(d["early"]-anchor[161:301,:245])))
            assert out["early_error"]<1.e-5
            original=np.array([np.sum(region&(z["first"]<=s)) for s in range(161,301)])
            assert np.array_equal(q["breaks"][:140],original)
            out["energy160"]=h["initial"][0]
            out["trajectory"]={}
            for t in (161,180,200,203,220,240,260,280,300,420,500,866,1000,2000,5000,10000):
                out["trajectory"][str(t)]={k:float(v[:t-160].sum() if k in
                    ("external","dk","dk_positive","viscous","fracture","defect","contact") else v[t-161]) for k,v in q.items()}
        assert not q["contact"].any() and not q["external"].any()
        out["refinement"][str(factor)]=dict(hash=sha(f),broken=int(q["breaks"][-1]),
             changed=int((current^refmask).sum()),last=float(first[region].max()),
             peak_step=int(np.argmax(q["kinetic"])+161),peak_kin=float(q["kinetic"].max()),
             final_defect=float(q["defect"].sum()),peak_defect=float(np.abs(q["defect"].cumsum()).max()),
             relative_end=float(abs(q["defect"].sum())/h["initial"][0]),
             relative_peak=float(np.abs(q["defect"].cumsum()).max()/h["initial"][0]))
    rest=read(folder/"rest.json")
    assert rest["sha"]==sha(folder/"relaxed.npz") and rest["baseline"]==sha(folder/"glass1.npz")
    calm=dict(np.load(folder/"relaxed.npz",allow_pickle=False))
    assert np.array_equal(calm["live"][0]&region,refmask) and int(calm["step"])==rest["steps"]
    assert rest["settled"] and all(z["settled"] for z in rest["history"][-2:])
    assert all(not h["settled"] for h in rest["history"][:-2])
    for r in rest["history"]:
        hit=(not r["breaks"] and r["speed"]<1.e-5 and r["drift"]<1.e-5 and r["force"]<1.e-4)
        assert hit==r["settled"] and r["anchored"]==125 and r["detached"]==0
    for r in rest["history"][-2:]:
        t=r["step"]-10000
        q=calm["log"][t-500:t]
        assert abs(q[:,9].max()-r["speed"])<1.e-10 and abs(q[:,10].max()-r["force"])<1.e-10
        assert not q[:,17].any()
    out["rest"]=rest
    out["settled_delta"]=float(abs(calm["x"][0,:245]-ref[:245]).max())
    case=read(folder/"second.json")
    assert case["origin"]==rest["sha"] and case["step"]==rest["steps"]
    v=dict(np.load(folder/"second.npz",allow_pickle=False))
    assert np.array_equal(v["a"],a) and np.array_equal(v["b"],b)
    outer=region&~v["core"][a]&~v["core"][b]
    x=v["x"]
    assert x.shape==(601,12,281,3) and np.isfinite(x).all()
    for i,r in enumerate(case["conditions"]):
        active=v["prior"][i]&region
        new=(v["first"][i]>0)&active
        q=table(v,i)
        assert not q["dead_force"].any() and not q["invalid"].any() and not q["anchor_shift"].any()
        assert int((~v["prior"][i]&region).sum())==r["old"]
        assert int(new.sum())==r["new"] and int((new&outer).sum())==r["new_outer"]
        assert r["new"]==int(q["new_breaks"].sum()) and r["new420"]==int(q["new_breaks"][:420].sum())
        if i<4:
            assert not new.any() and not q["contact"].any()
        else:
            assert int(np.flatnonzero(q["contact"]>0.)[0]+1)==r["onset"]
        assert np.array_equal(x[0,i,245:],x[0,(i//4)*4,245:])
        if r["arm"]=="aged":
            assert np.array_equal(x[0,i,:245],calm["x"][0,:245])
        if r["arm"]=="damage_only":
            assert np.array_equal(x[0,i,:245],ref[:245]) and np.array_equal(v["prior"][i]&region,refmask)
        out["branches"].append(r)
    for i in (4,8):
        pairs=[]
        for j,k in ((i,i+2),(i+1,i+3)):
            a0=(v["first"][j]>0)&v["prior"][j]&region
            b0=(v["first"][k]>0)&v["prior"][k]&region
            assert np.array_equal(a0,b0)
            np.testing.assert_array_equal(v["first"][j,a0],v["first"][k,b0])
            pairs.append(dict(timed_matched=int(a0.sum()),trajectory_max=float(np.max(abs(x[:,j,:245]-x[:,k,:245])))))
        out["confirm"][str(i)]=pairs
    out["second_hash"]=sha(folder/"second.npz")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    q=inspect(a.folder,a.original)
    path=RESULT/"glass_audit.json"
    if a.check:
        import json
        def same(x,y):
            if isinstance(x,dict):
                assert set(x)==set(y)
                for k,v in x.items():
                    same(v,y[k])
            elif isinstance(x,list):
                for z,w in zip(x,y,strict=True):
                    same(z,w)
            elif isinstance(x,float):
                assert np.isclose(x,y,rtol=1.e-7,atol=1.e-9)
            else:
                assert x==y
        same(q,read(path))
    else:
        put(path,q)
    print("PASS: 3 step sizes, verified energy identity, 2 rest windows, 12 continuations, 4 exact new-break sets and times")
