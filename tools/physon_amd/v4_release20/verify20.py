"""Replay frozen FT18–20 decisions from independent-unit CSV files. No PyTorch or network."""
import json
import sys
from pathlib import Path
import argparse
import hashlib
import csv
import zipfile
import numpy as np
from statistics import mean

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
U=SRC.parent/"v4_transfer"
K=SRC.parent/"v4_transferlab"
R=TOP/"results/amd_v04_transfer"
P=TOP/"results/amd_v04_transferlab"
F=TOP/"results/amd_v04_release20"
sys.path[:0]=[str(p) for p in (U,SRC.parent/"v4_ft",SRC.parent/"v4_fusekit",SRC.parent/"v4_field")]
from verify4 import sha,read,pinned,table,check_files,check_queue,result
from verify_kit14 import accounting
from journal20 import PRIOR_PHASES,CONFIGS
from counts20 import DEV,TRAIN,offset
from layout20 import SHARDS,assignment,size,span,SEEDS,GROUPS,METHODS
from stats20 import PRIMARY,summarize
from rank20 import candidates,rank,FAMILIES,assignment as development
from policy17 import choose16

SEAL="61cd96812e07ff77bb7abdf729083ee6d5e35325c57161eef88970f5611c84f5"
PANEL="704861f03ce1a58f3a7cb8e6cf65cd1fbc5a450db85c297cb502ceb24c98250c"


def close(value,expected):
    if expected is None:
        assert value in (None,""),value
    elif isinstance(expected,(str,bool)):
        assert str(value)==str(expected),(value,expected)
    else:
        assert np.isclose(float(value),float(expected),rtol=1.e-8,atol=1.e-10),(value,expected)


def compare(a,b):
    assert len(a)==len(b),(len(a),len(b))
    for old,new in zip(a,b):
        assert old.keys()==new.keys()
        for name,x in new.items():
            close(old[name],x)


def verify_choices(cfg):
    rows=[result(R,"gridab",f"gridA_{i}") for i in range(12)]
    prior=read(R/"optics.json")
    for key,values in prior["alarms"].items():
        for style,x in zip(("clean","noise","novel","both"),values["values"]):
            y=np.mean([z["costs"][key] for a in rows if a["quality"]==style for z in a["rows"]],0)
            np.testing.assert_allclose(x,y,atol=1.e-12)
        assert values["levels"][int(np.argmin(values["cost"]))]==cfg["alarm"][key]
    agree=read(R/"agreement.json")
    assert agree["threshold"]==cfg["alarm"]["coherent"]==agree["levels"][int(np.argmin(agree["cost"]))]
    gate=read(R/"gatechoice.json")
    score=[]
    for j in range(8):
        r=[q for i in (2*j,2*j+1) for q in result(R,"selecta",f"selectA_{i}")["rows"]]
        score.append(mean(x["shape"]+.25*x["hidden"]+.20*x["pos"]+.05*x["vel"]+.003*x["j_err"] for x in r))
    np.testing.assert_allclose(score,gate["loss"],atol=1.e-12)
    assert cfg["alarm"]["gain"]==result(R,"selecta",f"selectA_{2*int(np.argmin(score))}")["setting"]["gain"]
    inverse,_=choose16([result(R,"gridab",f"gridB_{i}") for i in range(16)])
    assert inverse==cfg["decode"] and prior["prior"]==cfg["prior"]
    plane=read(R/"plane.json")
    assert max(plane["scores"],key=lambda t:t["score"])["setting"]==plane["policy"]==cfg["plane"]
    types={k:read(R/(k+".json")) for k in FAMILIES.values()}
    for grid in types.values():
        assert min(grid["scores"],key=lambda t:t["cost"])["settings"]==grid["policy"]
    shortlist=read(R/"shortlist.json")
    assert shortlist["cells"]==candidates(types) and shortlist["selection"]==sha(U/"rank20.py")
    records=[result(R,"shortlist",f"profileE_{j}") for j in range(32)]
    for i,a in enumerate(records):
        assert a["source"]=="vcal" and (a["j"],a["seed"])==development(i)
        assert a["shortlist"]==sha(R/"shortlist.json")
    rows,best=rank(records,shortlist["cells"])
    final=read(R/"finalv.json")
    assert best["policy"]==final["settings"] and best["index"]==final["winner"]
    assert cfg["volume"]==[best["policy"][0],best["policy"][2]]
    for row,stored in zip(rows,final["ranked"]):
        close(row["cost"],stored["cost"])
    assert cfg["merge"] and all(result(R,"packing",f"profileB_{i}")["equal"] for i in range(4))


def training():
    spec=pinned("lock.json",R,U)
    assert sha(R/"lock.json")==SEAL and sha(R/"strategy.json")==spec["strategy"]
    assert spec["parents"]==[sha(R.parent/("amd_v04_"+s)/"lock.json") for s in ("field","confirm17")]+[
                  read(R.parent/"amd_v04_final17/package.json")["sha"]]
    assert spec["primary"]==json.loads(json.dumps(PRIMARY)) and spec["draws"]==50000
    assert spec["sizes"]==GROUPS and spec["methods"]==json.loads(json.dumps(METHODS))
    assert spec["seeds"]==list(SEEDS) and spec["shards"]==json.loads(json.dumps(SHARDS))
    data=read(R/"strategy.json")
    assert data["policy"]==spec["policy"] and data["weights"]==spec["weights"]
    assert data["choices"]=={k:sha(R/(k+".json")) for k in CONFIGS}
    assert data["code"]==sha(U/"selection20.py")
    for k,n in dict(PRIOR_PHASES,guard=6,empty=2).items():
        queue=check_queue(R,k,n)
        assert queue["registered"]<queue["finished"]<spec["at"]
        if k not in ("guard","empty"):
            assert queue["finished"]<data["at"]
        for job in queue["jobs"]:
            if k=="guard":
                row=result(R,k,job["name"])
                assert row["status"]=="PASS" and row["audit"]["matched"] and row["policy"]==spec["strategy"]
            if k=="empty":
                row=result(R,k,job["name"])
                assert row["empty"] and row["matched"] and row["strategy"]==spec["strategy"]
    weights={}
    features={}
    for part in DEV:
        label="ab" if part in "AB" else part.lower()
        pilot=result(R,"pilot"+label,"pilot"+part+"_101")
        best=max(pilot["probes"],key=lambda z:z[z["selected"]]["rate"])
        assert best["eager"]["batch"]==pilot["batch"] and best["selected"]==pilot["selected"]
        for j in SEEDS:
            z=result(R,"fit"+label,f"fit{part}_{j}")
            assert z["seed"]==j and z["part"]==part
            assert z["best"]==min(v[1] for v in z["curve"])==z["curve"][z["choice"]-1][1]
            assert z["batch"]==pilot["batch"] and len(z["curve"])==z["epochs"]
            assert z["n"]==pilot["n"] and z["work_units"]==z["n"]*z["epochs"]
            weights[z["name"]]=z["sha"]
        for j in range(DEV[part]+TRAIN[part]):
            z=result(R,("init" if j==0 else "cache")+label,f"data{part}_{j}")
            assert (z["source"],z["offset"],z["seed"])==offset(part,j)
            if part=="E":
                assert z["info"]["block"]>=128
            features[z["name"]]=z["sha"]
    assert features==data["features"] and len(features)==382
    assert weights==spec["weights"] and len(set(weights.values()))==40
    verify_choices(spec["policy"])
    return spec


def panel(spec):
    q=check_queue(R,"new",73)
    scored=check_queue(R,"score",256)
    p=read(R/"panel.json")
    assert p["lock"]==SEAL and sha(R/"panel.json")==PANEL and p["independent"]==2752
    assert spec["at"]<q["registered"]<q["finished"]<p["at"]<scored["registered"]
    assert all(p["sizes"][k]==GROUPS[k] for k in "ABP")
    files={"models/"+n:h for n,h in spec["weights"].items()}
    files.update({"work/"+n:h for n,h in read(R/"strategy.json")["features"].items()})
    seen={}
    for part in "ABP":
        for j,(g,i) in enumerate(SHARDS[part]):
            z=result(R,"new",f"new{part}_{j}")
            assert (z["part"],z["index"],z["group"],z["j"])==(part,j,g,i)
            assert p["files"][z["file"]["name"]]==z["file"]
            files["data/"+z["file"]["name"]]=z["file"]["sha"]
            if part!="P":
                assert z["info"]["paired"] and z["info"]["probe"]<=2.e-5
                key=z["info"]["random"]
                assert key not in seen
                seen[key]=(part,j)
                if part=="B":
                    assert z["info"]["impacts"]==dict(strike=64,side=64,twist=0,cycle=0,notch=64)
    assert len(seen)==60
    receipt=read(R/"tables/summary.json")
    assert receipt["lock"]==SEAL and receipt["panel"]==PANEL and not receipt["violations"]
    assert receipt["program"]==sha(U/"export20.py")
    totals=np.zeros(3,dtype=np.int64)
    cover=set()
    for part in "ABP":
        subtotal=np.zeros(3,dtype=np.int64)
        for i in range(size(part)):
            z=result(R,"score",f"score{part}_{i}")
            seed,indices=assignment(part,i)
            assert z["panel"]==PANEL and z["blocks"]==indices
            assert (z["seed"],z["index"],z["part"])==(seed,i,part)
            assert len(z["logs"])==len(indices)
            for j,row in zip(indices,z["logs"]):
                assert row["input_hash"]==result(R,"new",f"new{part}_{j}")["input_hash"]
                assert (part,seed,j) not in cover
                cover.add((part,seed,j))
                assert all(v.get("finite",True) and v.get("excess",0.)<=.001 for v in row["paths"].values())
            files["stats/"+z["name"]]=z["sha"]
            v=[z["work_units"],z["scored_steps"],z["saved_steps"]]
            assert v==[64*sum(r[k] for r in z["logs"]) for k in ("forecast","steps","saved")]
            subtotal+=np.asarray(v)
        totals+=subtotal
        expected=receipt["stages"][part]
        assert list(subtotal)==[expected[k] for k in ("trajectories","steps","saved")]
        assert subtotal[1]+subtotal[2]==len(SHARDS[part])*8*64*dict(A=17*160,B=26*160,P=10*128)[part]
    assert len(cover)==73*8 and list(totals)==[receipt[k] for k in ("trajectories","substeps","saved")]
    assert len(files)==751 and files==read(R/"tables/inventory.json")["files"]
    assert list(totals[:2])==[read(R/"account/usage.json")[k] for k in ("scored_rollouts","scored_substeps")]
    return receipt


def cells(part):
    n=sum(GROUPS[part].values())
    block=32 if part=="B" else 128
    columns=None
    layout=None
    data={}
    for key in METHODS[part]:
        shards=[]
        for i in range(0,n,block):
            f=R/f"tables/{part}/{key}_{i:04d}.csv"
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
    if part=="B" or part=="V":
        for g,num in zip(GROUPS[part],(36,54,48,36,72,36)):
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
                    np.testing.assert_array_equal(ref,streams[k][a:b])
    if part=="B":
        a,b=span(part,"blank")
        np.testing.assert_array_equal(streams["field"][a:b],streams["prior"][a:b])
        np.testing.assert_array_equal(streams["paired"][a:b],streams["prior"][a:b])
    if part=="P":
        a,b=span(part,"main")
        for m in ("X","XB"):
            for k in (m+"_prev",m+"_new"):
                obj=streams[k][a:b].mean(1)
                ref=streams[m+"_LATCH"][a:b].mean(1)
                rates=(col(obj,"drag255")<=.95*col(ref,"drag255"))&(col(obj,"lost255")<=1.05*col(ref,"lost255"))
                test=next(z for z in table(R,"metrics_P") if z["group"]=="main" and z["path"]==k)
                assert int(rates.sum())==int(test["joint_n"])
                close(float(rates.mean()),float(test["joint_rate"]))

def checks(part):
    names,data,ids=cells(part)
    independent(part,names,data)
    rows,seeds,pairs,gates=summarize(part,data,names)
    compare(table(R,"metrics_"+part),rows)
    compare(table(R,"seeds_"+part),seeds)
    curves=table(R,"series_"+part)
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
    return pairs,gates


def portable(archive):
    report=read(P/"package.json")
    replay=read(P/"examples.json")
    stamp=report["meta"]
    original=read(R.parent/"amd_v04_final17/package.json")
    assert report["program"]==sha(K/"package20.py") and replay["script"]==sha(K/"replay20.py")
    assert stamp["lock"]==SEAL and stamp["parent"]==original["sha"]
    assert stamp["policy"]==read(R/"strategy.json")["policy"]
    assert len(stamp["files"])==643 and sum(k.endswith(".pt") for k in stamp["files"])==224
    assert all(stamp["files"]["earlier/"+k]==h for k,h in original["meta"]["files"].items())
    assert stamp["files"]["earlier/replication.json"]==original["manifest"]
    assert all(stamp["files"]["weights/"+k]==v for k,v in read(R/"lock.json")["weights"].items())
    for path,h in stamp["files"].items():
        if path.startswith("models/"):
            code=(U/Path(path).name).read_bytes()
            if path.endswith("shield20.py"):
                code=code.split(b"def risk_loss(")[0].rstrip()+b"\n"
            assert hashlib.sha256(code).hexdigest()==h
    assert stamp["files"]["transfer20.py"]==sha(K/"transfer20.py")
    assert not any(k.endswith("_truth.npz") for k in stamp["files"])
    assert replay["package"]==report["sha"]
    check_queue(P,"qa",4)
    examples={}
    routes=fields=0
    for part in "ABVP":
        rec=result(P,"qa","kit"+part+"_101")
        assert rec["isolated"] and rec["source"]=="dev" and rec["n"]==64
        assert rec["package"]==report["sha"] and rec["script"]==sha(K/"downstream.py")
        assert rec["runner"]==sha(K/"isolated20.py")
        for key,values in rec["fields"].items():
            assert all(values.values())
            fields+=len(values)
            routes+=1
        for key,h in rec["examples"].items():
            assert key not in examples and replay["files"][key]==h
            examples[key]=h
    assert len(examples)==36 and len(replay["files"])==49 and routes==17
    assert all(replay["files"][k]==h for k,h in report["sample"]["references"].items())
    local=read(P/"portable.json")
    assert local["package"]==report["sha"] and local["script"]==sha(SRC/"contract20.py")
    assert [v["seed"] for v in local["rows"]]==list(SEEDS)
    assert all(not v["violations"] and len(v["models"])==5 for v in local["rows"])
    if archive:
        files=dict(stamp["files"],**{"release.json":report["manifest"]})
        for record,root,contents in ((report,"physon-transfer",files),(replay,"replays",replay["files"])):
            path=archive/record["name"]
            assert sha(path)==record["sha"] and path.stat().st_size==record["size"]
            with zipfile.ZipFile(path) as fp:
                assert len(fp.namelist())==len(contents)
                for name,h in contents.items():
                    assert ".." not in name and not Path(name).is_absolute()
                    raw=fp.read(root+"/"+name)
                    assert hashlib.sha256(raw).hexdigest()==h
                    if name=="release.json":
                        assert json.loads(raw)==stamp
    print("PASS portable archive",routes,"CUDA paths",fields,"field hashes and 8 CPU seeds",flush=True)


def main():
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path)
    opt=p.parse_args()
    count=sum(check_files(a,b) for a,b in ((R,U),(P,K),(F,SRC)))
    spec=training()
    receipt=panel(spec)
    budget=accounting([("transfer",R),("runtime",P)])
    assert budget["steps"]==receipt["substeps"] and budget["rollouts"]==receipt["trajectories"]
    tests=[]
    flags=[]
    for part in ("A","B","V","P"):
        pairs,decisions=checks(part)
        tests+=pairs
        flags+=decisions
    assert len(tests)==receipt["comparisons"] and len(flags)==8
    compare(table(R,"paired"),tests)
    compare(table(R,"gates"),flags)
    portable(opt.archive)
    print("PASS",count,"SHA entries",len(tests),"paired tests",sum(q["passed"] for q in flags),"/ 8",budget)


if __name__=="__main__":
    main()
