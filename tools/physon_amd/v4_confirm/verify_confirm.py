"""Offline verification of the independent FT3 panel. Standard Python and NumPy only."""
from pathlib import Path
import sys
import csv
import numpy as np

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
R=TOP/"results/amd_v04_confirm"
FT=R.parent/"amd_v04_ft"
FW=R.parent/"amd_v04_window"
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import audit_leases,check_files,check_queue,sha,read,policy,table
from cross4 import DIMS,gates,resample

PRIMARY=(("ft19","risk19"),("ft32","hybrid32"))
STAGE=("record19","A019","risk19","A032","hybrid32","ft_record19","ft19","ft_record32","ft32",
       "base19","base32","one19","one32","base_one19","base_one32")
EXTRA=("now19","now32","self19","self32","node_drop19","bond_drop19","region_drop19",
       "neighbor_drop19","damage_frozen32")
CONTROL=(("ft19","now19"),("ft32","now32"),("ft19","self19"),("ft32","self32"),
         ("ft19","node_drop19"),("ft19","bond_drop19"),("ft19","region_drop19"),
         ("ft19","neighbor_drop19"),("ft32","damage_frozen32"))
MORE=(("ft19","ft_record19"),("ft32","ft_record32"),("ft19","A019"),("ft32","A032"),
      ("ft19","base19"),("ft32","base32"),("one19","base_one19"),("one32","base_one32"),
      ("A019","record19"),("risk19","A019"),("hybrid32","A032"),("base19","risk19"),("base32","hybrid32"),("ft19","one19"),("ft32","one32"))
SLICES={"nominal":(0,512),"low":(512,576),"stress":(576,704)}


def setup():
    lock=read(R/"lock.json")
    assert lock["seeds"]==list(range(101,117)) and lock["mask_seeds"]==list(range(101,109))
    assert lock["ft1"]==sha(FT/"frozen.json") and lock["ft2"]==sha(FW/"frozen.json")
    assert lock["old"]==sha(R.parent/"amd_v03_p33r/seal.json")
    assert lock["paths"]==list(STAGE) and lock["controls"]==list(EXTRA)
    assert lock["primary"]==[list(t) for t in PRIMARY] and lock["rng"]==2026124040 and lock["bootstrap"]==50000
    assert sha(FT/"sources.json")==sha(R/"sources.json")==sha(FW/"sources.json")
    for key,h in lock["programs"].items():
        name=Path(key).name
        if name=="launch.py":
            path=SRC.parent/"v3_p2/launch.py"
        elif name=="legacy4.py":
            path=SRC.parent/"v4_ft/legacy4.py"
        elif key.startswith("protocol/"):
            path=TOP/"docs"/name
        else:
            path=SRC/name
        assert sha(path)==h,name
    for phase,n in (("pilot",1),("controls",16),("controls-eval",16),("speed-r1",1),("new",11),("score",80)):
        check_queue(R,phase,n)
    pilot=read(R/"pilot/pilotMask_101.json")["result"]
    assert all(p["identity"] and p["replay"]["ste_exact"] for p in pilot["checks"].values())
    parent=read(FT/"frozen.json")
    for tag in ("now","self"):
        for seed in range(101,109):
            r=read(R/f"controls/{tag}_{seed}.json")["result"]
            w=r["fit"]
            assert r["prior"]==parent["weights"][f"ablate_C{tag}_{seed}.pt"]
            assert w["epochs"]==3 and w["batch"]==16 and w["graph"] and w["windows"]==12288
            assert w["lr"]==.0001 and w["delta"]>0 and w["kind"]=="STE"
            assert min(w["curve"],key=lambda v:v["valid"])["epoch"]==w["chosen"]
            path=R/f"controls-eval/val{tag}_{seed}.json"
            q=read(path)["result"]
            policy(q)
            assert q["weights"]==w["weights"]==lock["weights"][f"{tag}_{seed}.pt"]
            assert sha(path)==lock["policies"][path.name]
    fail=read(R/"speed/queue.json")
    assert any(fail["codes"].values()) and fail["jobs"][0]["status"]=="pending"
    speed=read(R/"speed-r1/speed_101.json")["result"]
    assert speed["status"]=="PASS" and speed["blocked"] and speed["damage_changed"]>0
    assert sha(R/"speed-r1/speed_101.json")==lock["speed"]
    for trial in speed["trials"]:
        ratio=np.median([z["eager"]["seconds"] for z in trial["reps"]])/np.median([z["graph"]["seconds"] for z in trial["reps"]])
        np.testing.assert_allclose(ratio,trial["speedup"])
        assert trial["use_graph"]==bool(ratio>1.02 and all(z["match"] for z in trial["reps"]))
    assert speed["selected"]==speed["trials"][1]["use_graph"]==False
    assert max(read(R/p/"queue.json")["finished"] for p in ("controls-eval","speed-r1"))<lock["at"]
    assert read(FW/"frozen.json")["at"]<lock["at"]<read(R/"new/queue.json")["registered"]
    panel=read(R/"panel.json")
    assert panel["lock"]==sha(R/"lock.json") and len(panel["files"])==44
    assert panel["modes"]==[[128]*4,[16]*4,[32]*4]
    assert read(R/"new/queue.json")["finished"]<panel["at"]<read(R/"score/queue.json")["registered"]
    assert lock["starts"]==[2100000,2110000,2120000] and lock["sizes"]==[512,64,128]
    files={}
    for i in range(11):
        q=read(R/f"new/new_{i}.json")["result"]
        expected=0 if i<8 else 1 if i==8 else 2
        assert q["group"]==expected and q["sigma"]==[.25,.25,.35][expected]
        assert q["start"]==lock["starts"][expected]+i*64-sum(lock["sizes"][:expected])
        assert q["config"]==2026124001+expected
        files.update({z["name"]:z["sha"] for z in q["files"]})
    assert files==panel["files"]
    return lock


def workloads(lock):
    work=steps=logical=0
    ids=set()
    timing={}
    for job in range(80):
        seed=job%16+101
        q=read(R/f"score/paired_{job}.json")["result"]
        offsets=lock["partitions"][job//16]
        assert q["offsets"]==offsets and q["seed"]==seed and q["panel"]==sha(R/"panel.json")
        aux=seed<=108 and offsets[0]<8
        methods=STAGE+EXTRA if aux else STAGE
        assert list(methods)==q["methods"] and q["n"]==64*len(offsets)
        for label,p in q["prepared_controls"].items():
            if label=="full":
                f=FW/f"refit-eval/devSTE_{seed}.json"
            elif label=="base":
                f=FT/f"fit-eval/validateC_{seed}.json"
            else:
                assert label in ("now","self") and aux
                f=R/f"controls-eval/val{label}_{seed}.json"
            assert p==read(f)["result"]["controls"]
        old=read(R.parent/"amd_v03_p33r"/("baseline" if seed==101 else "train")/f"chain_{seed}.json")
        assert old["result"]["calibration"]["settings"]==q["old_settings"]
        for name,ref in q["reused"].items():
            assert name in STAGE[-4:] and ref==("base" if name.startswith("base") else "ft")+name[-2:]
        for g in q["groups"]:
            b=g["batch"]
            assert b in offsets and (seed,b) not in ids
            ids.add((seed,b))
            assert set(g["paths"])==set(methods)-set(q["reused"])
            for name in methods:
                logical+=64
                key=q["reused"].get(name,name)
                d=g["paths"][key]
                assert d["n"]==64 and d["steps"]==(180 if key.endswith("19") else 128)
                if name!=key:
                    assert d["limit"]==1.
                else:
                    if name not in STAGE[:5]:
                        role="base" if name.startswith("base") else "now" if name.startswith("now") else "self" if name.startswith("self") else "full"
                        p=q["prepared_controls"][role][str(4*int(name[-2:]))]
                        assert d["limit"]==(1. if name in STAGE[-4:] else p["limit"])
                        assert d["read_scale"]==p["scale"]
                    work+=64
                    steps+=64*d["steps"]
                if b<8:
                    timing.setdefault(name,[]).append(d)
                assert d["finite"] and d["violations"]==0 and max(d["residual"])<=32*np.finfo(np.float32).eps
                assert not d["captured"]
    assert len(ids)==16*11 and logical==(16*11*len(STAGE)+8*8*len(EXTRA))*64
    use=audit_leases(R)
    q=read(R/"tables/summary.json")
    assert use["nonzero"]==1 and use["scored_rollouts"]==work==q["trajectories"]
    assert use["scored_substeps"]==steps==q["substeps"] and logical==q["paired_cells"]
    for z in table(R,"performance"):
        vals=timing[z["name"]]
        assert len(vals)==int(z["batches"])
        np.testing.assert_allclose([float(z["median"]),float(z["peak"])],
                                   [np.median([r["seconds"] for r in vals]),max(r["peak"] for r in vals)])
    return use,q


def scores():
    raw={}
    modes=None
    masks={k:np.ones((704,4),bool) for k in ("19","32")}
    for name in STAGE+EXTRA:
        n,s=(704,16) if name in STAGE else (512,8)
        data=table(R,"error_"+name)
        assert len(data)==n*s
        values=np.array([[float(z[k]) for k in DIMS] for z in data]).reshape(n,s,-1)
        raw[name]=values
        assert all(int(q["seed"])==101+i%s and int(q["family"])==i//s for i,q in enumerate(data))
        m=np.array([int(t["mode"]) for t in data]).reshape(n,s)
        assert (m==m[:,0:1]).all()
        ok=np.array([[int(t["valid8"]),int(t["valid16"])] for t in data],bool).reshape(n,s,2)
        assert (ok==ok[:,:1,:]).all()
        if modes is None:
            modes=m[:,0]
        assert np.array_equal(modes[:n],m[:,0])
        if name in ("record19","A032"):
            masks[name[-2:]][:n,1:3]=ok[:,0,:]
        assert np.array_equal(masks[name[-2:]][:n,1:3],ok[:,0,:])
    for label,(a,b) in SLICES.items():
        assert np.bincount(modes[a:b]).tolist()==[(b-a)//4]*4
    return raw,masks,modes


def compare_rows(rows,expected):
    assert len(rows)==len(expected)
    for row,v in zip(rows,expected):
        for key,val in v.items():
            if isinstance(val,str):
                assert row[key]==val
            else:
                np.testing.assert_allclose(float(row[key]),val,atol=2.e-10,rtol=1.e-7)


def recompute():
    raw,mask,modes=scores()
    stats=table(R,"metrics")
    seeds=table(R,"seeds")
    for group,(a,b) in SLICES.items():
        for key in (STAGE+EXTRA if group=="nominal" else STAGE):
            series=raw[key][a:b]
            for j,h in enumerate(("after8","after16","end")):
                ok=mask[key[-2:]][a:b,j+1]
                if not ok.any():
                    continue
                value=next(q for q in stats if q["name"]==key and q["h"]==h and q["group"]==group)
                assert int(value["n"])==int(ok.sum())
                pred=series[ok,:,j]
                np.testing.assert_allclose([pred.mean(),np.quantile(pred.mean(1),.95)],
                                           [float(value["pos"]),float(value["p95"])],atol=1.e-11)
                if h=="end":
                    by_seed=[z for z in seeds if z["name"]==key and z["h"]==h and z["group"]==group]
                    np.testing.assert_allclose(series[:,:,2].mean(0),[float(t["pos"]) for t in by_seed],atol=1.e-11)
                    np.testing.assert_allclose(series[:,:,3].mean(),float(value["vel"]),atol=1.e-11)
                    if group!="low":
                        f1=[2*float(r["tp"])/(2*float(r["tp"])+float(r["fp"])+float(r["fn"])) for r in by_seed]
                        np.testing.assert_allclose(np.mean(f1),float(value["f1"]),atol=1.e-10)
                    else:
                        assert float(value["true"])==0
    pairs=table(R,"paired")
    expected=[]
    for group,(a,b) in (("nominal",SLICES["nominal"]),("stress",SLICES["stress"])):
        vals=resample({k:raw[k][a:b] for k in STAGE},{k:v[a:b] for k,v in mask.items()},PRIMARY+MORE,
                      draws=50000 if group=="nominal" else 10000)
        expected.extend(dict(group=group,**p) for p in vals)
    vals=resample({k:v[:512,:8] for k,v in raw.items()},{k:v[:512] for k,v in mask.items()},CONTROL,draws=10000)
    expected.extend(dict(group="nominal",**p) for p in vals)
    compare_rows(pairs,expected)
    segmented=[]
    for code,label in enumerate(("X","Y","biaxial","oblique")):
        sel=np.where(modes[:512]==code)[0]
        groups={k:v[sel] for k,v in mask.items()}
        cells={k:raw[k][sel] for k in STAGE}
        segmented.extend(dict(load=label,**row) for row in resample(cells,groups,PRIMARY,draws=10000,rng=2026124041+code))
    compare_rows(table(R,"loads"),segmented)
    # Spot the main endpoints independently with explicit sampled indices instead of count weights.
    rng=np.random.default_rng(2026124040)
    endpoints=np.stack([raw[a][:512,:,2]-raw[b][:512,:,2] for a,b in PRIMARY],2)
    estimates=[]
    for _ in range(100):
        i=rng.integers(0,512,(500,512))
        j=rng.integers(0,16,(500,16))
        means=endpoints[i].mean(1)
        estimates.append(means[np.arange(500)[:,None],j].mean(1))
    intervals=np.quantile(np.concatenate(estimates),[.0125,.9875],axis=0)
    outcome=gates(expected,stats,table(R,"performance"),PRIMARY)
    stored=read(R/"tables/summary.json")["primary"]
    for i,(candidate,rec) in enumerate(zip(outcome,stored)):
        assert candidate["candidate"]==rec["candidate"] and candidate["old"]==rec["old"]
        np.testing.assert_allclose(intervals[:,i],[rec["low"],rec["high"]],atol=1.e-11)
        pos=rec["high"]<0 and rec["wins"]>=12
        combined=pos and rec["p16"]<=.02 and rec["velocity"]<=.02 and rec["f1_change"]>=-.01 and rec["false_positive"]==0.
        cost=rec["wall"]<=2 and rec["memory"]<=2
        assert candidate["position"]==rec["position"]==pos
        assert candidate["joint"]==rec["joint"]==combined and candidate["all_pass"]==rec["all_pass"]==(combined and cost)
    return outcome


def main(hashes=True):
    assert __debug__
    n=check_files(R,SRC) if hashes else 0
    lock=setup()
    usage,summary=workloads(lock)
    outcomes=recompute()
    print("PASS FT3",n,"files, 704 sources,",usage["scored_rollouts"],"actual rolls;",
          "primary intervals re-estimated directly, joint",[(v["candidate"],v["joint"]) for v in outcomes])


if __name__=="__main__":
    main()
