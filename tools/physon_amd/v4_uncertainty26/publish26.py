"""Turn private, signed per-batch receipts into public, label-free per-specimen sufficient statistics."""
import csv
from datetime import datetime
import gzip
import io
import json
import math
from pathlib import Path
import shutil
import sys
from verify26 import (np,RESULT,SEAL,PANELS,sha,read,
                      columns,check_sources,audit_records,summarize)


def write(path,payload):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False,sort_keys=True)
        f.write("\n")


def publish_scores(home):
    (RESULT/"metrics").mkdir(exist_ok=True)
    schema=None
    batches={}
    for panel,n in PANELS.items():
        stage="repeat" if panel in ("held","pulse") else "test"
        parts=[]
        for start in range(0,n,64):
            key=f"{stage}_{panel}_{start:04d}"
            src=home/"scores"/(key+".npz")
            row=read(src.with_suffix(".json"))
            assert row["sha"]==sha(src) and row["lock"]==SEAL
            batches[key]=row
            with np.load(src,allow_pickle=False) as z:
                dims={k:list(z[k].shape[2:]) for k in z.files}
                if schema is None:
                    schema=dims
                assert dims==schema
                parts.append({k:z[k] for k in z.files})
        d={k:np.concatenate([p[k] for p in parts],1) for k in schema}
        index=np.indices((8,n,2)).reshape(3,-1).T
        index[:,0]+=101
        data=[index]+[d[k].reshape(16*n,-1) for k in sorted(schema)]
        values=np.concatenate(data,1)
        target=RESULT/"metrics"/(panel+".csv.gz")
        with target.open("xb") as raw:
            with gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0,compresslevel=7) as stream:
                with io.TextIOWrapper(stream,encoding="ascii",newline="\n") as text:
                    text.write(",".join(columns(schema))+"\n")
                    np.savetxt(text,values,delimiter=",",fmt="%.17g")
        print(panel,values.shape,target.stat().st_size,flush=True)
    write(RESULT/"schema.json",schema)
    write(RESULT/"batches.json",batches)


def receipts(home):
    jobs=[]
    for r in sorted((home/"records").iterdir()):
        if not r.is_dir():
            continue
        def text(key):
            return (r/key).read_text(encoding="utf8").strip()
        with (r/"samples.csv").open(encoding="utf8") as stream:
            rows=list(csv.reader(stream))[1:]
        first=datetime.strptime(rows[0][0],"%Y/%m/%d %H:%M:%S.%f")
        samples=[]
        for date,idx,mem,util,power in rows:
            stamp=datetime.strptime(date,"%Y/%m/%d %H:%M:%S.%f")
            assert int(idx)==int(text("gpu"))
            samples.append([(stamp-first).total_seconds(),int(mem),int(util),float(power)])
        elapsed=lambda a,b:(datetime.fromisoformat(text(b).replace("Z","+00:00"))-
                             datetime.fromisoformat(text(a).replace("Z","+00:00"))).total_seconds()
        jobs.append(dict(job=r.name,gpu=int(text("gpu")),start=text("start"),acquired=text("acquired"),
                         end=text("end"),rc=int(text("rc")),source=text("source"),
                         seconds=elapsed("start","end"),leased=elapsed("acquired","end"),
                         peak_mib=max(z[1] for z in samples),samples=samples,
                         costs=[json.loads(line) for line in text("timing.jsonl").splitlines()]))
    jobs.sort(key=lambda x:x["start"])
    formal=[r for r in jobs if r["job"].startswith("formal")]
    total=sum(x["leased"] for x in jobs)
    secs=sum(x["leased"] for x in formal)
    span=(datetime.fromisoformat(max(r["end"] for r in formal).replace("Z","+00:00"))-
          datetime.fromisoformat(min(r["start"] for r in formal).replace("Z","+00:00"))).total_seconds()
    count=sum(c["n"]*c["actions"] for x in formal for c in x["costs"] if c["stage"]=="forecast")
    assert count==sum(PANELS.values())*16
    summary=dict(gpu_seconds=total,peak_mib=max(r["peak_mib"] for r in jobs),
                 samples=sum(len(r["samples"]) for r in jobs),formal_gpu_seconds=secs,
                 formal_elapsed=span,scored=count,per_gpu_hour=3600*count/secs,per_second=count/span)
    write(RESULT/"compute.json",dict(jobs=jobs,summary=summary,
                                  columns=["elapsed_seconds","memory_MiB","utilization_percent","power_W"]))


def publish_metadata(home):
    files=(("seal.json","seal.json"),("calibration/rule.json","rule.json"),
           ("models26/inputs.json","first-inputs.json"),("models26b/inputs.json","next-inputs.json"),
           ("models26/benchmark.json","benchmark.json"))
    for src,dst in files:
        f=RESULT/dst
        assert not f.exists()
        shutil.copyfile(home/src,f)
    sources={"first":"models26","next":"models26b"}
    fit={k:[read(home/v/f"fit_{seed}.json") for seed in range(101,109)] for k,v in sources.items()}
    write(RESULT/"training.json",fit)
    checks=dict(legacy=read(home/"records/smokeA/matched.json"),restart=read(home/"records/coldA/parity.json"),
                integration={f.stem:read(f) for f in sorted((home/"checks").glob("*.json"))})
    write(RESULT/"checks.json",checks)
    receipts(home)


def checksums():
    safe=sorted(p for p in RESULT.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    with (RESULT/"SHA256SUMS").open("x",encoding="ascii",newline="\n") as f:
        for path in safe:
            f.write(sha(path)+"  "+path.relative_to(RESULT).as_posix()+"\n")


def main():
    home=Path(sys.argv[1])
    RESULT.mkdir(exist_ok=True)
    if not (RESULT/"seal.json").exists():
        publish_metadata(home)
    if not (RESULT/"batches.json").exists():
        publish_scores(home)
    seal=check_sources()
    print("Audit",audit_records(seal),flush=True)
    if not (RESULT/"summary.json").exists():
        out=summarize()
        write(RESULT/"summary.json",out)
        print("FT26",out["primary"],"FT26R",out["additional"],flush=True)
    if not (RESULT/"SHA256SUMS").exists():
        checksums()


if __name__=="__main__":
    main()
