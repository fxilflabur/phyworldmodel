"""A read-only local inference distribution. Only exported public acquisitions go into the input folder."""
import sys,os,shutil,hashlib,json,zipfile,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE=Path(os.environ["RUN24"])
FAST=Path(os.environ["TEMP24"])
TARGET=FAST/"stable"/"FT24"
OUTPUT=BASE/"products"
ROOT=BASE/"source"
PRIMARY="0c3d97929a31a2a1"
REVISED="864b184ca3992f76"
DISPLAY="654648f332cdce2f"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def install():
    assert read(BASE/"records/illustrations/done.json")["ok"]
    TARGET.mkdir(parents=True)
    shutil.copytree(FAST/"physon-continuity",TARGET/"parent")
    for key in (PRIMARY,REVISED):
        origin=ROOT/key
        dest=TARGET/"source"/key
        dest.mkdir(parents=True)
        for k,h in read(origin/"manifest.json").items():
            assert sha(origin/k)==h
            shutil.copyfile(origin/k,dest/k)
        shutil.copyfile(origin/"manifest.json",dest/"manifest.json")
    (TARGET/"private").mkdir()
    for k in ("primary","revision"):
        lock=BASE/"private"/(k+".json")
        shutil.copyfile(lock,TARGET/"private"/lock.name)
        for f,h in read(lock)["weights"].items():
            file=BASE/"private"/f
            assert sha(file)==h
            shutil.copyfile(file,TARGET/"private"/file.name)
    (TARGET/"inputs").mkdir()
    for k in ("base","trio","long","tie","five","aliases","blank"):
        name=k+".npz"
        shutil.copyfile(OUTPUT/"samples"/name,TARGET/"inputs"/name)
    for name in ("ft24.py","names24.py"):
        shutil.copyfile((BASE/"stable24.py") if name=="ft24.py" else ROOT/DISPLAY/name,TARGET/name)
    source=ROOT/"17836c0b3ce4b40a"
    assert sha(source/"sums24.py")==read(source/"manifest.json")["sums24.py"]
    shutil.copyfile(source/"sums24.py",TARGET/"sums24.py")
    shutil.copyfile(BASE/"test_sums24.py",TARGET/"test_sums24.py")
    shutil.copyfile(BASE/"FT24-runtime.md",TARGET/"README.md")
    index={k.relative_to(TARGET).as_posix():sha(k) for k in sorted(TARGET.rglob("*")) if k.is_file()}
    (TARGET/"inventory.json").write_text(json.dumps(index,sort_keys=True,indent=2)+"\n",encoding="utf8")
    arc=OUTPUT/"FT24-stable.zip"
    with zipfile.ZipFile(arc,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(TARGET.rglob("*")):
            if f.is_file(): z.write(f,f.relative_to(TARGET.parent).as_posix())
    with zipfile.ZipFile(arc) as z: assert z.testzip() is None
    print("INVENTORY",len(index),sum(k.endswith(".pt") for k in index),sha(arc),arc.stat().st_size,flush=True)


def test(pair):
    seed,method=pair
    f=OUTPUT/f"stable_{seed}_{method}.txt"
    env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
             CUDA_VISIBLE_DEVICES="-1",PYTHONDONTWRITEBYTECODE="1")
    with f.open("xb") as fp:
        result=subprocess.run([sys.executable,"-I","-B","-u","ft24.py","--test","--method",method,"--seed",str(seed)],
             cwd=TARGET,stdout=fp,stderr=subprocess.STDOUT,env=env)
    print("CPU",seed,method,result.returncode,flush=True)
    return result.returncode


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1]=="install":
        install()
    elif sys.argv[1]=="tests":
        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses=list(pool.map(test,[(i,mode) for i in range(101,109) for mode in ("refined","set")]))
            assert not any(statuses)
    else: raise SystemExit("Choose install or tests")
