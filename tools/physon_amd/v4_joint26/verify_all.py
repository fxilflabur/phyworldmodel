"""One read-only entry point for both archived Physon rounds. Public checks need Python and NumPy."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
TOOLS=HERE.parent
ROOT=TOOLS.parents[1]
RESULT=ROOT/"results"
P24=RESULT/"amd_v04_equivariance24"
P25=RESULT/"amd_v04_resolution25"
P26=RESULT/"amd_v04_uncertainty26"
PROGS=["v4_analysis23/verify23.py","v4_equivariance24/verify24.py","v4_resolution25/verify25.py","v4_uncertainty26/verify26.py"]


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""): h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def held(name):
    p=Path(name)
    assert not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name
    return name


def entries(buf):
    result={}
    for line in buf.decode("utf-8-sig").splitlines():
        h,name=line.split("  ",1)
        assert name not in result and len(h)==64
        result[held(name)]=h.lower()
    return result


def validate_files(folder):
    got=entries((folder/"SHA256SUMS").read_bytes())
    for name,h in got.items():
        target=(folder/name).resolve()
        assert target.is_relative_to(folder) and sha(target)==h,name
    return len(got)


def zipcheck(z,manifest,prefix):
    paths=[held(v) for v in z.namelist()]
    assert len(paths)==len(set(paths)) and z.testzip() is None
    buf=z.read(prefix+manifest)
    files=entries(buf) if manifest=="SHA256SUMS" else json.loads(buf)
    if manifest=="release.json": files=files["files"]
    assert {p for p in paths if not p.endswith("/")}=={prefix+manifest,*(prefix+held(k) for k in files)}
    for name,h in files.items():
        assert hashlib.sha256(z.read(prefix+name)).hexdigest()==h,name
    return files


def verify25(folder):
    with ZipFile(folder/"FT25-offline.zip") as z:
        files=zipcheck(z,"release.json","FT25/")
        assert len(files)==745
        for seed,h in read(P25/"lock.json")["weights"].items():
            assert files[f"private/weights/lift_{seed}.pt"]==h
        for seed,row in read(P25/"multi/lock.json")["weights"].items():
            for name in ("M","V"):
                assert files[f"private/multi/{name}_{seed}.pt"]==row[name]
            assert files[f"private/weights/lift_{seed}.pt"]==row["lift"]
            assert row["set"]==read(P24/"primary.json")["weights"]["set_"+seed+".pt"]
    with ZipFile(folder/"FT25-private-evidence.zip") as z:
        proof=zipcheck(z,"SHA256SUMS","FT25-evidence/")
        assert len(proof)==574
        for local,inner in (("lock.json","sealed"),("multi/lock.json","multi/test")):
            assert proof["private/"+inner+"/lock.json"]==sha(P25/local)
    print("PASS FT25 & FT25M offline files, 16 paired operators, sealed adaptations and private evidence")


def verify26(folder):
    def digest(buf):return hashlib.sha256(buf).hexdigest()
    with ZipFile(folder/"FT26-offline.zip") as z:
        runtime=zipcheck(z,"inventory.json","FT26-offline/")
    with ZipFile(folder/"FT26S-extension.zip") as z:
        ext=zipcheck(z,"extension.json","FT26-offline/extension/")
    assert len(runtime)==848 and len(ext)==13
    for addon,tag in ((False,"FT26"),(True,"FT26S")):
        root=P26/"risk" if addon else P26
        with ZipFile(folder/(tag+"-private-evidence.zip")) as z:
            assert not z.testzip() and len(set(z.namelist()))==len(z.namelist())
            assert all(held(k) for k in z.namelist())
            seal=read(root/"seal.json")
            assert digest(z.read("seal.json"))==sha(root/"seal.json")
            if addon:
                for key,h in seal["weights"].items():
                    assert ext[key]==digest(z.read("weights/"+key))==h
                batches={row["task"]:row for row in read(root/"proof.json")}
            else:
                for variant,name in (("first","models26/"),("next","models26b/")):
                    for key,h in seal["weights"][variant].items():
                        assert runtime[name+key]==digest(z.read(name+key))==h
                batches=read(root/"batches.json")
            assert len(batches)==(4 if addon else 17)
            for key,v in batches.items():
                assert digest(z.read("scores/"+key+".npz"))==v["sha"]
                assert json.loads(z.read("scores/"+key+".json"))==v
    print("PASS FT26, FT26R & FT26S, 24 trained weights, 21 sealed score shards and both distributions")


def video_check(folder,decode):
    info=read(folder/"FT24-26-research.json")
    video=folder/"FT24-26-research.mp4"
    assert info["sha"]==sha(video) and info["seconds"]==72 and info["frames"]==1440
    assert info["fps"]==20 and len(info["views"])==7
    assert sum(len(r["frames"]) for r in info["views"])==info["frames"]
    for row in info["views"]:
        assert sha(folder/held(row["lab"]))==row["sha"]
        t=row["frames"]
        assert t==sorted(t) and t[0] in (0,80) and sorted(set(t))==list(range(t[0],161,4))
    if decode:
        r=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_streams","-of","json",str(video)]))["streams"]
        assert len(r)==1 and r[0]["codec_name"]=="h264" and int(r[0]["nb_read_frames"])==info["frames"]
        assert (r[0]["width"],r[0]["height"])==(1600,900)
    print("PASS offline playback, all scene clocks and file hashes")


def receipts():
    q=read(P24/"ledger.json")
    t=read(P25/"compute.json")["groups"]["all"]
    a=read(P26/"compute.json")["summary"]
    b=read(P26/"risk/compute.json")["summary"]
    assert q["queues"]["main24b"]["complete"]==50 and q["queues"]["r24_score"]["complete"]==23
    assert q["queues"]["bridge_final"]["complete"]==10 and q["queues"]["precision_final"]["complete"]==21
    assert len(read(P25/"training.json"))==16 and len(read(P26/"risk/training.json"))==8
    secs=[q["seconds"],t["leased_s"],a["gpu_seconds"]+b["total"]]
    assert abs(sum(secs)-12139.297)<.01
    print("GPU hours by project",*(round(s/3600,5) for s in secs),"total",round(sum(secs)/3600,5))


def child(prog,args):
    cmd=[sys.executable,"-B","-X","utf8",str(TOOLS/prog),*map(str,args)]
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf8")
    if r.returncode: raise RuntimeError(prog+"\n"+r.stdout[-3500:])
    print("PASS",prog,r.stdout.strip().splitlines()[-1][:180],flush=True)


def main():
    if not __debug__: raise RuntimeError("Use Python without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,help="Extracted FT24-26 archive")
    p.add_argument("--previous",type=Path,help="Extracted FT21-23 archive")
    p.add_argument("--no-video",action="store_true",help="Verify hashes but skip ffprobe decoding")
    p.add_argument("--jobs",type=int,choices=(1,2,3,4),default=2)
    args=p.parse_args()
    work=[[] for _ in PROGS]
    if args.previous:
        prior=args.previous.resolve()
        assert sha(prior/"physon-ft21-23-integrated.zip")==read(P24/"primary.json")["predecessor"]
        work[0]=["--archive",prior]+(["--no-video"] if args.no_video else [])
    if args.archive:
        folder=args.archive.resolve()
        work[1]=["--archive",folder/"ft24"]
        work[3]=["--archive",folder/"ft26"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending=[pool.submit(child,prog,params) for prog,params in zip(PROGS,work,strict=True)]
        for future in pending:future.result()
    receipts()
    if args.archive:
        for tag in ("ft24","ft25","ft26"):
            print("PASS",tag,validate_files(folder/tag),"archive hashes")
        verify25(folder/"ft25")
        verify26(folder/"ft26")
        child("v4_equivariance24/viz/build24.py",[folder/"ft24","--check"])
        v=read(folder/"ft24/view-check.json")
        assert not v["errors"] and v["orders"]==120 and v["offline"] and len(v["widths"])==10
        video_check(folder,not args.no_video)
    print("PASS FT21-26, with negative results retained. Public scoring requires no model weights.")


if __name__=="__main__":
    main()
