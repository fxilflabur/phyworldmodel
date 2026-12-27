"""Independent replication audit. The earlier 7/8 decision remains separate."""
from pathlib import Path
import sys
import hashlib
import argparse
import numpy as np
import json
import zipfile
from statistics import mean
from verify20 import SRC,TOP,U,P,R,F,SEAL,sha,pinned,read,check_queue,table,result,compare,close,accounting
Y=SRC.parent/"v4_confirm20"
T=TOP/"results/amd_v04_confirm20"
sys.path.insert(0,str(Y))
from design_y20 import SHARDS,GROUPS,METHODS,SEEDS,size,assignment,span
from stats_y20 import PRIMARY,summarize,general
from margin20 import GRID,summarize as first_rank
from constrained20 import judge,route

YHASH="f35a41bfe997121970f6c1913d7214c49906eaece11c0c72e018545cb14a9428"
PANEL="884e8433fd28fe7c8ea1a6e314d9bbceb1355bb685be1e7afc836c7ddb024a6e"
TRAINING={"probe":1,"prices":3,"init":2,"cache":226,"pilot":2,"fit":16,"margin":16,"finalp":24,
          "tuneab":32,"paired0":1,"paired1":15,"ceiling":32,"check":6}


def choices():
    spec=pinned("lock.json",T,Y)
    assert sha(T/"lock.json")==YHASH and spec["parent"]==SEAL and spec["package"]==read(P/"package.json")["sha"]
    assert spec["seeds"]==list(SEEDS) and spec["draws"]==50000
    assert spec["sizes"]==GROUPS and spec["arms"]==json.loads(json.dumps(METHODS))
    assert spec["primary"]==json.loads(json.dumps(PRIMARY)) and spec["strategy"]==sha(T/"strategy.json")
    z=read(T/"strategy.json")
    assert spec["weights"]==z["weights"] and spec["policy"]==z["policy"]
    for k,h in z["choices"].items():
        assert sha(T/(k+".json"))==h
    q=read(T/"matched/queue.json")
    assert not any(j["status"]=="done" for j in q["jobs"])
    assert sum(j["status"]=="failed" and j["error"]=="TypeError" for j in q["jobs"])==3
    assert q["finished"]<read(T/"paired0/queue.json")["registered"]
    weights={}
    inputs={}
    for phase,count in TRAINING.items():
        q=check_queue(T,phase,count)
        assert q["registered"]<q["finished"]<spec["at"]
        if phase!="check":
            assert q["finished"]<z["at"]
        for job in q["jobs"]:
            row=result(T,phase,job["name"])
            if phase in ("init","cache"):
                assert row["source"]==("dev" if row["index"]<(4 if row["part"]=="A" else 8) else "fit")
                inputs[row["name"]]=row["sha"]
            if phase=="fit":
                assert row["best"]==min(t[1] for t in row["curve"])==row["curve"][row["choice"]-1][1]
                assert row["epochs"]==len(row["curve"])
                config=result(T,"pilot","pilot"+row["part"]+"_101")
                assert row["batch"]==config["batch"] and row["graph"]==(config["selected"]=="graph")
                weights[row["name"]]=row["sha"]
            if phase=="check":
                assert row["strategy"]==spec["strategy"] and row["status"]=="PASS" and row["source"]=="dev"
                assert set(row["methods"])==set(METHODS[row["part"]])
                if row["part"]=="P":
                    assert "current_clock_only" in row["checks"]
    assert len(inputs)==228 and len(set(weights.values()))==16 and weights==z["weights"] and inputs==z["features"]
    optical=read(T/"optical.json")
    assert optical["terminal"][0]==min(optical["gate_trials"],key=lambda x:x["cost"])["threshold"]
    assert optical["field"]==[[.3,.5,.7,.85,1.][int(np.argmin(optical["objective"]))],
                                  [.25,.30,.35,.40,.45,.50,.55,.60][int(np.argmax(optical["links"]))]]
    assert z["policy"]["field"]==optical["field"] and z["policy"]["terminal"]==optical["terminal"]
    proposed=read(T/"choice.json")
    raw=[result(T,"margin",f"gridP_{j}") for j in range(16)]
    order=first_rank(raw,list(range(len(GRID))))
    indexes=[q["index"] for q in order[:5]]
    assert proposed["indices"]==indexes
    for u,v in zip(order,proposed["ranking"]):
        close(u["score"],v["score"])
    second=first_rank([result(T,"finalp",f"compareP_{j}") for j in range(24)],indexes)
    assert list(second[0]["settings"])==z["policy"]["dynamic"]
    feed=read(T/"feedback.json")
    winner=max(feed["candidates"],key=lambda r:r["score"])
    both=max([v for v in feed["candidates"] if v["choice"][0]=="paired"],key=lambda r:r["score"])
    assert feed["best"]==winner["choice"] and z["policy"]["chosen"]==feed["best"][0]
    rows=[result(T,"ceiling",f"extraP_{j}") for j in range(32)]
    assert all((row["seed"],row["block"])==route(j) and row["source"]=="fit" for j,row in enumerate(rows))
    final=judge(rows)
    assert z["policy"]["paired"]==list(final[0]["params"])==read(T/"ceiling-choice.json")["settings"]
    return spec


def audit_panel():
    lock=choices()
    assert sha(T/"panel.json")==PANEL
    issued=read(T/"panel.json")
    p=check_queue(T,"new",61)
    s=check_queue(T,"score",168)
    assert issued["lock"]==YHASH and issued["independent"]==2624
    assert lock["at"]<p["registered"]<p["finished"]<issued["at"]<s["registered"]
    original=read(T/"strategy.json")
    inventory={"models/"+k:v for k,v in original["weights"].items()}
    inventory.update({"work/"+k:v for k,v in original["features"].items()})
    totals=np.zeros(3,dtype=np.int64)
    registered=set()
    for area in "ABP":
        for i,(g,j) in enumerate(SHARDS[area]):
            u=result(T,"new",f"new{area}_{i}")
            assert (u["part"],u["index"],u["group"],u["j"])==(area,i,g,j)
            assert issued["files"][u["file"]["name"]]==u["file"]
            inventory["data/"+u["file"]["name"]]=u["file"]["sha"]
            if area!="P":
                assert u["info"]["seed"] not in registered and u["info"]["twins"] and u["info"]["probe"]<2.e-5
                registered.add(u["info"]["seed"])
        seen=set()
        for j in range(size(area)):
            z=result(T,"score",f"score{area}_{j}")
            seed,blocks=assignment(area,j)
            assert z["panel"]==PANEL and z["seed"]==seed and z["blocks"]==blocks
            assert len(z["logs"])==len(blocks)
            for index,log in zip(blocks,z["logs"]):
                assert log["input_hash"]==result(T,"new",f"new{area}_{index}")["input_hash"]
                assert (seed,index) not in seen
                seen.add((seed,index))
                assert all(t.get("finite",True) and t.get("max_gap",0.)<=.001 for t in log["paths"].values())
            inventory["stats/"+z["name"]]=z["sha"]
            measured=[z["work_units"],z["scored_steps"],z["saved_steps"]]
            assert measured==[64*sum(q[name] for q in z["logs"]) for name in ("forecast","steps","saved")]
            totals+=np.array(measured)
        assert len(seen)==len(SHARDS[area])*8
    stats=read(T/"tables/summary.json")
    assert stats["panel"]==PANEL and stats["lock"]==YHASH and not stats["violations"]
    assert stats["program"]==sha(Y/"export_y20.py")
    assert list(totals)==[stats["trajectories"],stats["substeps"],stats["saved"]]
    assert len(inventory)==473 and inventory==read(T/"tables/inventory.json")["files"]
    return stats

def cells(part):
    n=sum(GROUPS[part].values())
    block=32 if part=="B" else 128
    columns=None
    layout=None
    data={}
    for key in METHODS[part]:
        shards=[]
        for i in range(0,n,block):
            f=T/f"tables/{part}/{key}_{i:04d}.csv"
            with f.open("r",encoding="utf8") as fp:
                names=fp.readline().strip().split(",")
            if columns is None:
                columns=names
            assert names==columns and names[:3]==["scene","seed","stratum"]
            a=np.loadtxt(f,delimiter=",",skiprows=1)
            assert a.shape==(min(block,n-i)*8,len(names)) and np.isfinite(a).all()
            shards.append(a)
        x=np.concatenate(shards).reshape(n,8,-1)
        assert (x[:,:,0]==np.arange(n)[:,None]).all() and (x[:,:,1]==np.array(SEEDS)[None]).all()
        assert (x[:,:,2]==x[:,:1,2]).all()
        if layout is None:
            layout=x[:,0,2].astype(int)
        assert np.array_equal(layout,x[:,0,2])
        data[key]=x[:,:,3:]
    assert layout.min()>=0 and len(set(columns))==len(columns)
    if part=="P":
        for g in GROUPS[part]:
            a,b=span(part,g)
            assert np.bincount(layout[a:b]).tolist()==[(b-a)//4]*4
    if part=="B":
        for g,num in zip(GROUPS[part],(72,36,54,36,36)):
            a,b=span(part,g)
            assert (layout[a:b]==num).all()
    return columns[3:],data,layout


def independent(part,names,streams):
    col=lambda z,k:z[...,names.index(k)]
    for key,z in streams.items():
        if part=="P":
            assert max(abs(col(z,k)).max() for k in ("closure","kin_closure"))<=2.e-6
            np.testing.assert_allclose(col(z,"leakage"),col(z,"old_impulse")+col(z,"new_impulse"),
                                       atol=.0002,rtol=.000002)
        if part=="A":
            assert (col(z,"immediate")<=col(z,"by_two")).all()
            assert (col(z,"found")+col(z,"early")==col(z,"ever")).all()
            if key.endswith("_off"):
                assert not col(z,"ever").any()
        if part=="B":
            np.testing.assert_array_equal(col(z,"etp")+col(z,"efn"),col(z,"missing"))
            np.testing.assert_allclose(col(z,"pos"),np.mean([col(z,k+"_pos") for k in ("side","twist","cycle","notch")],0))
        if part=="V":
            np.testing.assert_allclose(col(z,"leakage"),sum(col(z,k) for k in ("initial","earlier","later")))
            np.testing.assert_allclose(col(z,"support"),(col(z,"twin0")+col(z,"twin1"))*.5)
            assert (col(z,"hard")<=col(z,"support")+1.e-7).all()
    if part=="A":
        a,b=span(part,"missing")
        for label in ("still","kick"):
            ref=streams[label+"_off"][a:b]
            for k in streams:
                if k.startswith(label):
                    np.testing.assert_array_equal(ref[:,:,:-2],streams[k][a:b,:,:-2])
    if part=="B":
        a,b=span(part,"blank")
        np.testing.assert_array_equal(streams["joint"][a:b],streams["prior"][a:b])
        np.testing.assert_array_equal(streams["original"][a:b],streams["prior"][a:b])
    if part=="P":
        a,b=span(part,"main")
        for m in ("X","XB"):
            for k in (m+"_prev",m+"_protected"):
                obj=streams[k][a:b].mean(1)
                ref=streams[m+"_LATCH"][a:b].mean(1)
                rates=(col(obj,"drag255")<=.95*col(ref,"drag255"))&(col(obj,"lost255")<=1.05*col(ref,"lost255"))
                test=next(z for z in table(T,"metrics_P") if z["group"]=="main" and z["path"]==k)
                assert int(rates.sum())==int(test["joint_n"])
                close(float(rates.mean()),float(test["joint_rate"]))


def checks(part):
    names,data,ids=cells(part)
    independent(part,names,data)
    rows,seeds,pairs,gates=summarize(part,data,names)
    compare(table(T,"metrics_"+part),rows)
    compare(table(T,"seeds_"+part),seeds)
    curves=table(T,"series_"+part)
    for group in GROUPS[part]:
        a,b=span(part,group)
        by_key={q["path"]:q for q in rows if q["group"]==group}
        for key,z in data.items():
            ref=by_key[key]
            sums=lambda k:z[a:b,:,names.index(k)].sum(0)
            den=2*sums("tp")+sums("fp")+sums("fn")
            if (den>0).all():
                close(ref["f1"],float((2*sums("tp")/den).mean()))
            tasks=("strike","side","twist","cycle","notch") if part=="B" else (None,)
            for task in tasks:
                label=key if task is None else key+"_"+task
                draw=[r for r in curves if r["path"]==label and r["group"]==group]
                assert len(draw)==dict(A=41,B=41,P=64,V=160)[part]
                if part=="B":
                    close(draw[-1]["pos"],ref[task+"_pos"])
                elif part=="A":
                    close(mean(float(v["shape"]) for v in draw[25:]),ref["shape"])
                else:
                    window=draw[-64:]
                    if part=="V":
                        close(mean(float(v["lost"]) for v in window),ref["support"])
                        for k,label in (("initial","initial"),("old","earlier"),("recent","later")):
                            close(.01*sum(float(v[k]) for v in window),ref[label])
                    else:
                        close(mean(float(v["lost"]) for v in window),ref["support_cost"])
                        for k,label in (("old","old_impulse"),("recent","new_impulse")):
                            close(.03*sum(float(v[k]) for v in window),ref[label])
    print("REPLAY",part,len(data),"routes",len(pairs),"contrasts",[(z["left"],z["passed"]) for z in gates],flush=True)
    if part=="B":
        assert read(T/"tables/summary.json")["general"]==general(rows)
    return pairs,gates




def verify_release(home):
    bundle=read(F/"package.json")
    sample=read(F/"examples.json")
    meta=bundle["meta"]
    first=read(P/"package.json")
    assert bundle["program"]==sha(SRC/"assemble_y20.py") and sample["script"]==sha(SRC/"show_y20.py")
    assert meta["parent"]==first["sha"] and meta["lock"]==YHASH
    assert meta["policy"]==read(T/"lock.json")["policy"]
    assert meta["files"]["first/release.json"]==first["manifest"]
    assert all(meta["files"]["first/"+k]==h for k,h in first["meta"]["files"].items())
    assert sum(name.endswith(".pt") for name in meta["files"])==240
    for k,h in read(T/"lock.json")["weights"].items():
        assert meta["files"]["weights/"+k]==h
    for k,h in meta["files"].items():
        if k.startswith("extension/"):
            assert h==sha(Y/Path(k).name)
    assert meta["files"]["revision20.py"]==sha(SRC/"revision20.py")
    assert bundle["sha"]==sample["package"] and len(sample["files"])==22
    check_queue(F,"qa",3)
    routes=fields=0
    proof={}
    for name in ("A","B","P"):
        z=result(F,"qa",f"release{name}_101")
        assert z["source"]=="dev" and z["isolated"] and z["n"]==64
        assert z["script"]==sha(SRC/"downstream.py") and z["runner"]==sha(SRC/"isolated_y20.py")
        assert z["package"]==bundle["sha"]
        for field in z["fields"].values():
            routes+=1
            assert all(field.values())
            fields+=len(field)
        proof.update(z["examples"])
    assert routes==13 and len(proof)==20
    proof.update(bundle["sample"]["references"])
    assert proof==sample["files"]
    if home:
        for record,folder,manifest in ((bundle,"physon-followup",dict(meta["files"],**{"recheck.json":bundle["manifest"]})),
                                      (sample,"late",sample["files"])):
            f=home/record["name"]
            assert sha(f)==record["sha"] and record["size"]==f.stat().st_size
            with zipfile.ZipFile(f) as fp:
                assert len(fp.namelist())==len(manifest)
                for name,h in manifest.items():
                    assert ".." not in name and not Path(name).is_absolute()
                    raw=fp.read(folder+"/"+name)
                    assert hashlib.sha256(raw).hexdigest()==h
                    if name=="recheck.json":
                        assert json.loads(raw)==meta
    local=read(F/"portable.json")
    assert local["package"]==bundle["sha"] and local["script"]==sha(SRC/"verify_runtime20.py")
    assert [v["seed"] for v in local["rows"]]==list(SEEDS)
    assert not any(row["violations"] for row in local["rows"])
    print("PASS release",routes,"isolated routes",fields,"tensor digests, CPU checks on all eight seeds")


def main():
    assert __debug__
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",type=Path)
    args=cli.parse_args()
    from verify4 import check_files
    count=check_files(T,Y)
    info=audit_panel()
    all_pairs=[]
    gates=[]
    for p in "ABP":
        t,z=checks(p)
        all_pairs+=t
        gates+=z
    compare(table(T,"paired"),all_pairs)
    compare(table(T,"gates"),gates)
    assert len(all_pairs)==info["comparisons"] and len(gates)==6
    verify_release(args.archive)
    usage=accounting([("primary",R),("kit",P),("confirmation",T),("final",F)])
    assert usage["nonzero"]==3 and not usage["overlap"]
    assert usage["rollouts"]==658432+info["trajectories"] and usage["steps"]==99811328+info["substeps"]
    print("PASS",count,"recheck file hashes",len(all_pairs),"comparisons",sum(v["passed"] for v in gates),"/ 6")
    print("ACCOUNT",usage)


if __name__=="__main__":
    main()
