"""Verify the sealed FT24 series. Public mode uses NumPy only. --archive adds byte and score provenance."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile
import analyze24 as a
import ledger24 as ledger
from numerics import report_precision as precision,test_sums24
from transfer import report_transfer as transfer
import numpy as np

ROOT=a.EVIDENCE
PACK="3a435ec172ea0c844fdbd13c7c9c1e58eede6af7d9ed3a5820a1a58e5e2e09e5"
PRIVATE="0a224319b416907ef981066ba1feb3cb1242ac15f7378cc12ad74452640edb90"
CATALOG=("tie","trio","long","five","more")
VERSIONS={"transfer":"bridge_final","precision":"precision_final"}


def source_locks():
    for key in ("primary","revision"):
        lock=a.bundle(key)
        data=(json.dumps(lock["files"],indent=2,sort_keys=True)+"\n").encode()
        assert ledger.digest(data)==lock["source"]
        assert len(lock["weights"])==16 and lock["seeds"]==list(range(101,109))
        assert lock["resampling"]==[50000,.975,6242601]
        for name,h in lock["files"].items():
            p=a.HERE
            if name.endswith(".md"): p=a.ROOT/"docs"
            elif key=="revision" and name not in ("env24.py","worker24.py","pool24.py"): p=p/"second"
            assert a.sha(p/name)==h,(key,p/name)
    assert a.bundle("revision")["primary"]==a.PINS["primary"]
    transfer.config()
    precision.config()


def catalog_table(source=None):
    path=ROOT/"tables/catalog.csv.gz"
    if source:
        keys=sorted(source[0])
        matrix=np.column_stack([np.concatenate([v[k].reshape(-1) for v in source]) for k in keys])
        with path.open("wb") as fp,gzip.GzipFile(fileobj=fp,mode="wb",filename="",mtime=0) as z,io.TextIOWrapper(z,encoding="ascii",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["materials","seed","family","twin",*keys])
            for i,row in enumerate(matrix):
                w.writerow([2+i//512,101+i//64%8,i//2%32,i%2,*[float(v) for v in row]])
    with gzip.open(path,"rt",encoding="ascii") as f:
        names=next(f).strip().split(",")
        x=np.loadtxt(f,delimiter=",")
    i=np.arange(2560)
    assert names[:4]==["materials","seed","family","twin"]
    assert np.array_equal(x[:,:4],np.stack([2+i//512,101+i//64%8,i//2%32,i%2],1))
    assert x.shape==(2560,24) and np.isfinite(x).all()
    if source: assert np.array_equal(x[:,4:],matrix)
    data={k:v.reshape(5,8,64) for k,v in zip(names[4:],x[:,4:].T,strict=True)}
    result={}
    for j,panel in enumerate(CATALOG):
        row={}
        for key in ("refined","set"):
            get=lambda k:data[key+"_"+k][j]
            peaks={k:float(abs(get(k)).max()) for k in ("mass","missing","first","x","v","impulse","unused")}
            assert max(peaks.values())==0
            assert (get("additional")>0).all()
            row[key]=dict(peaks=peaks,added_fraction=float(get("additional").mean()),shift=float(get("new_shift").mean()),
                          first_changed=int((get("new_time")!=0).sum()),shifted=int((get("new_shift")>0).sum()))
        result[panel]=row
    return result,data


def private_scores(z,products,rows,build):
    # Primary and revision tables are round-trip exports of original per-family score arrays.
    for key in ("primary","revision"):
        sources=a.get(ROOT/(key+"-sources.json"))["rows"]
        for panel,n in a.bundle(key)["plan"].items():
            col=a.fetch(key,panel)
            for row in [v for v in sources if v["panel"]==panel]:
                name="products/"+row["stage"]+"/"+row["name"]
                assert products[name]==row["sha"]
                s=row["start"]
                with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as d:
                    assert set(d.files)==set(col)
                    for k in d.files:
                        assert np.array_equal(d[k],col[k][:,s:s+32].reshape(8,64)),(key,panel,k)
    for key,tag in VERSIONS.items():
        meta=a.get(ROOT/key/"lock.json")
        plan=json.loads(z.read("records/"+tag+"/plan.json"))
        assert plan["tasks"]==meta["tasks"]
        cache={}
        for r in rows[tag]:
            name="products/"+key+"/"+r["file"]
            assert products[name]==r["sha"]
            mode=r["mode"]
            if mode not in cache:
                cache[mode]=transfer.scores(mode,transfer.PANELS[mode],None) if key=="transfer" else precision.fields(
                    ROOT/key/(mode+".csv.gz"),precision.PANELS[mode])
            col=cache[mode]
            start=r["offset"]-(0 if key=="transfer" else 30000)
            with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as d:
                assert set(d.files)==set(col)
                for k in d.files:
                    assert np.array_equal(d[k],col[k][:,start:start+64].reshape(4,128)),(key,mode,k)
    others={v["mode"]:v for tag in ("aliases","alias_trio_c") for v in rows[tag]}
    source=[]
    for name in CATALOG:
        path="products/catalog/"+name+".npz"
        assert products[path]==others[name]["sha"]
        with np.load(io.BytesIO(z.read(path)),allow_pickle=False) as v:
            source.append(dict(v))
    out,d=catalog_table(source if build else None)
    assert all(np.array_equal(d[k][j],values[k]) for j,values in enumerate(source) for k in d)
    return out


def check_kit(folder):
    kit=folder/"FT24-stable.zip"
    assert a.sha(kit)==PACK
    with ZipFile(kit) as z:
        items=ledger.checked_zip(z,"FT24/")
        assert len(items)==899 and sum(key.endswith(".pt") for key in items)==328
        for key in ("primary","revision"):
            assert items["private/"+key+".json"]==a.PINS[key]
            assert all(items["private/"+k]==v for k,v in a.bundle(key)["weights"].items())
        for dest,src in (("ft24.py","delivery/ft24.py"),("names24.py","delivery/names24.py"),
                        ("sums24.py","numerics/sums24.py"),("test_sums24.py","numerics/test_sums24.py")):
            assert items[dest]==a.sha(a.HERE/src)
        assert items["README.md"]==a.sha(a.ROOT/"docs/FT24-runtime.md")
        inputs={"shape","active","x","v","mass","materials","shell",*[f"{t}_{k}" for t in (20,44,68,96) for k in ("rgb","depth")]}
        for n in ("base","trio","long","blank","five","aliases","tie"):
            p="inputs/"+n+".npz"
            assert items[p]==a.sha(folder/"samples"/(n+".npz"))
            with np.load(io.BytesIO(z.read("FT24/"+p)),allow_pickle=False) as d:
                assert set(d.files)==inputs and (d["shell"]<0).any()
        return dict(sha=PACK,entries=len(items),weights=328,predecessor=a.bundle("primary")["predecessor"])


def private(folder,build=False):
    path=folder/"FT24-evidence.zip"
    assert a.sha(path)==PRIVATE
    with ZipFile(path) as z:
        tables,rows=ledger.derive_base(z)
        items=json.loads(z.read("inventory.json"))
        checked=json.loads(z.read("verified.json"))
        for f,(size,h) in checked.items():
            if f.startswith("products/samples/"):
                sample=folder/"samples"/Path(f).name
                assert a.sha(sample)==h and sample.stat().st_size==size
            if f.startswith("products/catalog/"): assert a.sha(folder/"catalog"/Path(f).name)==h
        tables["catalog"]=private_scores(z,items,rows,build)
        tables["catalog-sources"]=rows["aliases"]+rows["alias_trio_c"]
        tables["trace"]=rows["order_pilot"]+rows["order_trace"]
        for key,tag in VERSIONS.items():
            tables[key+"/sources"]=rows[tag]
        tables["cpu"].update(io=json.loads(z.read("products/stable-roundtrip.json")),
            restored=json.loads(z.read("products/gpu_to_cpu.json")),sums=json.loads(z.read("products/sum-check.json")))
        assert z.read("products/stable-roundtrip.json")==z.read("products/roundtrip.json")
        tables["benchmarks"]=dict(transfer=rows["bridge_pilot"],precision=rows["precision_speed2"])
        tables["package"]=dict(runtime=check_kit(folder),verified_files=len(checked),checked_bytes=sum(v[0] for v in checked.values()),
                               evidence=dict(sha=PRIVATE,entries=len(items)))
    for name,data in tables.items():
        path=ROOT/(name+".json")
        if build: a.put(path,data)
        else: assert a.get(path)==data,name
    print("PASS FT24 archive, 104 raw result shards, 5 catalog panels, 899 runtime entries, 910 receipts",flush=True)


def inspect():
    q=a.get(ROOT/"ledger.json")
    ledger.inspect_account(q)
    ledger.inspect_training(a.get(ROOT/"training.json"))
    ledger.inspect_contract(a.get(ROOT/"contract.json"))
    aliases=a.get(ROOT/"catalog-sources.json")
    assert sorted(v["k"] for v in aliases)==list(range(2,7))
    assert all(v["n"]==64 and v["seed"]==list(range(101,109)) and v["assay"]<=2.e-5 for v in aliases)
    a.assert_close(catalog_table()[0],a.get(ROOT/"catalog.json"))
    trace=a.get(ROOT/"trace.json")
    assert len(trace)==33
    assert all(row["offset"]>=40000 for row in trace)
    tr=[u for row in trace for u in row["traces"]]
    assert len(tr)==132 and {k for u in tr for k in u["reversal"]}=={"14"}
    assert sum(u["changed"].get("refined_p",{}).get("count",0) for u in tr)==9
    assert all(not u["changed"] or u["seed"]==104 and u["reversal"] for u in tr)
    for stage,tag in VERSIONS.items():
        meta=a.get(ROOT/stage/"lock.json")
        receipts=a.get(ROOT/stage/"sources.json")
        assert len(receipts)==len(meta["tasks"])==q["queues"][tag]["complete"]
        assert meta["source"][:16]==q["queues"][tag]["version"]
        for rec,t in zip(receipts,meta["tasks"],strict=True):
            assert rec["source"]==meta["source"] and rec["pins"]==meta["pins"] and rec["stage"]==meta["stage"]
            assert rec["residual"]<=2.e-5 and rec["seeds"]==meta["seeds"]
            assert rec["offset"]==t["offset"] and rec["mode"]==t["mode"] and rec.get("families",rec.get("n"))==64
    for key,version in (("primary","main24b"),("revision","r24_score")):
        meta=a.bundle(key)
        assert meta["source"]==q["versions"][q["queues"][version]["version"]]["source"]
        assert all(q["queues"][k]["version"]==v for k,v in meta["programs"].items())
    cpu=a.get(ROOT/"cpu.json")
    assert cpu["sums"]==test_sums24.run()
    assert cpu["io"]["script"]==a.sha(a.HERE/"delivery/audit_offline24.py")
    assert cpu["restored"]["script"]==a.sha(a.HERE/"delivery/cross_device24.py")
    assert len(cpu["io"]["trials"])==12 and sum(v["examples"] for v in cpu["restored"]["trials"])==120
    assert sum(v.get("different_first",0) for v in cpu["io"]["trials"])==5
    assert all(v["anchor_preserved"] and not any(v["renamed"].values()) and not v["changed_first"] for v in cpu["restored"]["trials"])
    for mode in ("stable","release","aligned"):
        assert len(cpu[mode])==40 and not any(v[k] for v in cpu[mode] for k in ("probability","position","restart"))
    print("PASS FT24 model sources, 32 training curves, timings, API contracts, 12 two-branch tests and 120 state replays",flush=True)


def files(build):
    out=ROOT/"SHA256SUMS"
    data="".join(a.sha(p)+"  "+p.relative_to(ROOT).as_posix()+"\n" for p in sorted(ROOT.rglob("*")) if p.is_file() and p!=out)
    if build: out.write_text(data,encoding="utf8",newline="\n")
    else:
        # File ordering by platform is not relevant.
        assert sorted(data.splitlines())==sorted(out.read_text(encoding="utf8").splitlines())


def main():
    if not __debug__: raise RuntimeError("Enable Python assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path)
    p.add_argument("--publish-scores",action="store_true",help="Reconstruct public receipts from the frozen local archive")
    args=p.parse_args()
    if args.publish_scores and not args.archive: p.error("Supply --archive with --publish-scores")
    source_locks()
    if args.archive: private(args.archive.resolve(),args.publish_scores)
    inspect()
    counts={}
    for key in ("primary","revision"):
        result=a.run(key,True)
        assert all(not q["symmetry"]["violations"] for q in result.values())
        assert all(result[panel]["gates"]["replacement"]==(key=="revision") for panel in ("base","cross"))
        counts[key]=sum(q["symmetry"]["checked"] for k,q in result.items() if k!="one")
    assert sum(counts.values())==36864
    link=transfer.run()
    assert sum(q["affected"] for q in link.values())==2
    assert not link["trio"]["gates"]["inverse_transfer"] and link["long"]["gates"]["inverse_transfer"]
    follow=precision.run()
    assert all(q["gates"]["stable_perm"] and q["gates"].get("accuracy",True) for q in follow.values())
    assert sum(q["comparisons"]["original_perm"]["above_envelope"] for q in follow.values())==5
    assert sum(q["comparisons"]["stable_perm"]["changed"] for q in follow.values())==0
    files(args.publish_scores)
    print("PASS FT24 and FT24R, frozen transfer with two misses, plus independent paired numerical confirmation")


if __name__=="__main__":
    main()
