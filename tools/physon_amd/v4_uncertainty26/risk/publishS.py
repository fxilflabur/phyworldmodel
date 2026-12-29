"""Export aggregate score tables and job receipts. The training cache remains private."""
from pathlib import Path
import sys
import shutil
import gzip
import io
import csv
import json
from datetime import datetime
from auditS import np,RESULT,sha,read,columns,summarize,check
from publish26 import write


def save_metrics(source):
    records=[]
    schema=None
    for panel in ("notch","joint"):
        batch=[]
        for j in range(2):
            f=source/"scores"/f"{panel}_{j}.npz"
            row=read(f.with_suffix(".json"))
            assert row["sha"]==sha(f)
            records.append(row)
            with np.load(f,allow_pickle=False) as z:
                parts={k:z[k] for k in z.files}
            dims={k:list(v.shape[2:]) for k,v in parts.items()}
            if schema is None:
                schema=dims
            assert schema==dims
            batch.append(parts)
        idx=np.indices((8,128,2)).reshape(3,-1).T
        idx[:,0]+=101
        blocks=[idx]+[np.concatenate([q[k] for q in batch],1).reshape(2048,-1) for k in sorted(schema)]
        with (RESULT/(panel+".csv.gz")).open("xb") as f:
            with gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0,compresslevel=7) as stream:
                with io.TextIOWrapper(stream,encoding="ascii",newline="\n") as text:
                    text.write(",".join(columns(schema))+"\n")
                    np.savetxt(text,np.concatenate(blocks,1),delimiter=",",fmt="%.17g")
    write(RESULT/"schema.json",schema)
    write(RESULT/"proof.json",records)


def receipts(home):
    jobs=[]
    for r in sorted((home/"s_records").iterdir()):
        def text(key):
            return (r/key).read_text(encoding="utf8").strip()
        stamp=lambda k:datetime.fromisoformat(text(k).replace("Z","+00:00"))
        samples=[]
        with (r/"samples.csv").open(encoding="utf8") as f:
            for i,(a,g,mem,util,watts) in enumerate(list(csv.reader(f))[1:]):
                assert int(g)==int(text("gpu"))
                t=datetime.strptime(a,"%Y/%m/%d %H:%M:%S.%f")
                if i==0:
                    first=t
                samples.append([(t-first).total_seconds(),int(mem),int(util),float(watts)])
        jobs.append(dict(job=r.name,gpu=int(text("gpu")),start=text("start"),acquired=text("acquired"),
                         source=text("source"),end=text("end"),rc=int(text("rc")),samples=samples,
                         leased=(stamp("end")-stamp("acquired")).total_seconds(),
                         costs=[json.loads(x) for x in text("timing.jsonl").splitlines()]))
    jobs.sort(key=lambda x:x["start"])
    formal=[j for j in jobs if j["job"].startswith("s_panel")]
    begin=min(j["start"] for j in formal)
    end=max(j["end"] for j in formal)
    elapsed=(datetime.fromisoformat(end.replace("Z","+00:00"))-datetime.fromisoformat(begin.replace("Z","+00:00"))).total_seconds()
    active=sum(j["leased"] for j in formal)
    report=dict(total=sum(j["leased"] for j in jobs),formal_time=elapsed,formal_gpu=active,
                peak_mib=max(z[1] for j in jobs for z in j["samples"]),samples=sum(len(j["samples"]) for j in jobs),
                per_second=4096/elapsed,per_gpu_hour=4096*3600/active)
    write(RESULT/"compute.json",dict(jobs=jobs,summary=report))


def main():
    home=Path(sys.argv[1])
    source=home
    RESULT.mkdir(exist_ok=True)
    if not (RESULT/"proof.json").exists():
        for name in ("seal","selection","inputs","bench"):
            shutil.copyfile(source/(name+".json"),RESULT/(name+".json"))
        write(RESULT/"training.json",[read(source/"weights"/f"model_{s}.json") for s in range(101,109)])
        receipts(home)
        save_metrics(source)
    out=summarize()
    print(out["checks"])
    if not (RESULT/"summary.json").exists():
        write(RESULT/"summary.json",out)
    if not (RESULT/"association.json").exists():
        from associationS import association
        from auditS import load
        write(RESULT/"association.json",{k:association(load(k),261511+j) for j,k in enumerate(("notch","joint"))})
    if not (RESULT/"SHA256SUMS").exists():
        rows=[sha(p)+"  "+p.name for p in sorted(RESULT.iterdir()) if p.is_file() and p.name!="SHA256SUMS"]
        (RESULT/"SHA256SUMS").write_text("\n".join(rows)+"\n",encoding="ascii",newline="\n")
    check()


if __name__=="__main__":
    main()
