"""Load paired counts and errors, with one family and two physical twins per resampled unit."""
import argparse,csv,gzip,io,json,hashlib
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RESULT=ROOT/"results/amd_v04_continuity"
LOCK="b5557a9a1fab6526526429ae9f450dd948bc74ecd1c9c9b864542a3928627db4"
VARIANTS=("none","first","both","late")
EXTRA={"ensemble":{"base":64,"joint":64},"geometry":{"base":64,"long":64}}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def put(p,z,check=False):
    path=Path(p)
    if check:
        assert read(path)==z,path
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(z,indent=2,ensure_ascii=False,allow_nan=False,sort_keys=True)+"\n",encoding="utf8",newline="\n")


def lock():
    assert sha(RESULT/"lock.json")==LOCK
    obj=read(RESULT/"lock.json")
    assert len(obj["weights"])==24 and obj["seeds"]==list(range(101,109))
    assert obj["split"]=="test" and obj["batch"]==32
    return obj


def valid(track,panel,d,n):
    assert all(v.shape==(8,n,2) and np.isfinite(v).all() for v in d.values())
    if track=="order":
        from order_stats import validate
        validate(d)
        return
    if track=="integration":
        from bridge_stats import validate_bridge
        validate_bridge(panel,d,n)
        return
    if track=="coverage":
        from coverage_stats import validate_coverage
        validate_coverage(panel,d,n)
        return
    if track in ("robust","recovery"):
        from confirmations import validate
        validate(track,panel,d,n)
        return
    if track=="events":
        for a in ("explicit","learned"):
            assert np.array_equal(d[a+"_any_none"],d["first_any_none"])
            assert (d[a+"_both_both"]<=d[a+"_second_both"]).all()
            assert (d[a+"_count_both"]<=2).all()
            assert ((d[a+"_second_both"]>=0)&(d[a+"_second_both"]<=1)).all()
        if panel=="blank":
            for name in ("none","first","both","late"):
                assert not d["learned_count_"+name].any() and not d["explicit_count_"+name].any()
                assert np.array_equal(d["dry_position_"+name],d["stream_position_"+name])
        for k in ("dry_actual_both","dry_actual_none","old_actual_both"):
            assert (d[k]==d[k][:1]).all()
    elif track=="world":
        assert (d["keep_earlier"]==d["old"]).all()
        assert not d["heal_earlier"].any() and not d["rebond_earlier"].any()
        assert (d["shuffle_earlier"]==d["old"]).all()
        assert (d["near_earlier"]+d["relaxed"]==d["old"]).all()
        same=d["old"]==0
        for k in ("position","response","coast","velocity"):
            assert np.array_equal(d["keep_"+k][same],d["heal_"+k][same])
        for k in ("keep_actual","keep_new","keep_control","missing","keep_coast_target"):
            assert (d[k]==d[k][:1]).all()
        for k in ("keep","shuffle","heal","rebond","history","near"):
            assert np.array_equal(d[k+"_new"],d["keep_new"])
    elif track=="breaks":
        for arm in ("original","direct","joint","timing"):
            g=lambda k:d[arm+"_"+k]
            assert (g("tp")<=g("same")).all() and (g("same")<=np.minimum(g("pred"),g("truth"))).all()
            assert np.array_equal(g("truth"),d["joint_truth"])
            assert (g("truth")==g("truth")[:1]).all()
            assert np.allclose(g("leakage"),g("initial")+g("earlier")+g("dynamic"),rtol=1.e-10,atol=1.e-11)
            assert (g("hard")<=g("support")+1.e-6).all()
    elif track=="geometry":
        assert all(np.abs(d[k]).max()<1.e-5 for k in ("mass","linear","angular","center"))
    elif track=="ensemble":
        assert (d["oracle_best"]<=d["map_position"]+1.e-8).all()
        assert np.isin(d["selected"],np.arange(4)).all()
    else:
        raise ValueError(track)


def collect(src,track):
    expected=lock()
    extra=track in EXTRA
    index=read(src/"index.json")
    if extra:
        assert (index["kind"],index["mode"],index["seeds"])==(track,"verify",expected["seeds"])
        assert index["sources"]==expected["version"]
    else:
        assert (index["track"],index["split"],index["lock"])==(track,"test",LOCK)
    wanted=EXTRA[track] if extra else expected["panels"][track]
    seen=set()
    for panel,total in wanted.items():
        rows=[]
        for j,item in enumerate(index["items"]):
            if item["panel"]!=panel:
                continue
            assert item["start"]==len(rows)*32 and (item["n"] if extra else item["families"])==32
            assert [m["seed"] for m in item["info"]]==expected["seeds"]
            assert all(m["residual" if extra else "max_residual"]<=2.e-5 for m in item["info"])
            if track=="world":
                assert all(m["exact_fields"]==12 for m in item["info"])
            f=src/(panel+f"_{item['start']:04d}.npz")
            assert sha(f)==item["sha"]
            if not extra:
                assert read(f.with_suffix(".json"))==item and item["lock"]==LOCK
            else:
                assert item["filename"]==f.name
            row={}
            with np.load(f,allow_pickle=False) as z:
                if not extra:
                    assert sorted(z.files)==item["columns"]
                for k in z.files:
                    arr=z[k].astype(np.float64)
                    if track=="events":
                        assert arr.shape==(8,64,4)
                        for i,v in enumerate(VARIANTS):
                            row[k+"_"+v]=arr[:,:,i]
                    else:
                        assert arr.shape==(8,64)
                        row[k]=arr
            seen.add(j)
            rows.append(row)
        assert total==len(rows)*32
        data={k:np.concatenate([q[k] for q in rows],1).reshape(8,total,2) for k in sorted(rows[0])}
        valid(track,panel,data,total)
        write_csv(track,panel,data)
        print("IMPORTED",track,panel,total,len(data),flush=True)
    assert len(seen)==len(index["items"])
    put(RESULT/"proof"/(track+".json"),index)


def path(track,panel):
    return RESULT/"metrics"/f"{track}_{panel}.csv.gz"


def write_csv(track,panel,d):
    file=path(track,panel)
    file.parent.mkdir(parents=True,exist_ok=True)
    keys=sorted(d)
    with file.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=6) as gz,io.TextIOWrapper(gz,encoding="ascii",newline="") as fp:
        w=csv.writer(fp,lineterminator="\n")
        w.writerow(["seed","family","twin",*keys])
        n=next(iter(d.values())).shape[1]
        arr=np.stack([d[k] for k in keys],axis=-1).reshape(-1,len(keys))
        for i,row in enumerate(arr):
            w.writerow([101+i//(n*2),(i//2)%n,i%2,*[(int(x) if x.is_integer() else x) for x in row]])
    reread=fetch(track,panel)
    assert all(np.array_equal(reread[k],v) for k,v in d.items())


def fetch(track,panel):
    file=path(track,panel)
    with gzip.open(file,"rt",encoding="ascii") as f:
        names=next(f).strip().split(",")
        arr=np.loadtxt(f,dtype=np.float64,delimiter=",")
    assert names[:3]==["seed","family","twin"] and len(set(names))==len(names)
    n=len(arr)//16
    if track in ("integration","order"):
        assert n==64 and panel in ("cross","base")
    elif track=="coverage":
        assert n==128 and panel in ("cross","base")
    elif track in ("robust","recovery"):
        from confirmations import EXPECTED
        assert n==EXPECTED[track][panel]
    else:
        assert n==(EXTRA[track] if track in EXTRA else lock()["panels"][track])[panel]
    ix=np.arange(len(arr))
    assert (arr[:,0]==101+ix//(2*n)).all() and (arr[:,1]==(ix//2)%n).all() and (arr[:,2]==ix%2).all()
    d={k:x.reshape(8,n,2) for k,x in zip(names[3:],arr[:,3:].T,strict=True)}
    valid(track,panel,d,n)
    return d


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("track",choices=("world","events","breaks","geometry","ensemble"))
    args=parser.parse_args()
    collect(args.source,args.track)
