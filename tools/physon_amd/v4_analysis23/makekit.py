"""Create a self-contained inference archive without any training cache or evaluation shards."""
import sys,os,shutil,json,hashlib,zipfile,time
from pathlib import Path

base=Path(os.environ["FT_ROOT"])
out=Path(os.environ["FT_RECEIPT"])
runtime=out/"physon-continuity"
here=Path(__file__).resolve().parent
from portable23 import PRIMARY,SENSOR,RECOVERY,MATERIAL,TRIAL,MOTION,CAMERA,PAIR

def digest(f):
    h=hashlib.sha256()
    with f.open("rb") as fp:
        for v in iter(lambda:fp.read(1024*1024),b""):
            h.update(v)
    return h.hexdigest()


def take(src,suffix,sha=None):
    path=(runtime/suffix).resolve()
    assert path.is_relative_to(runtime.resolve()) and src.is_file() and not src.is_symlink()
    if sha:
        assert digest(src)==sha
    path.parent.mkdir(parents=True,exist_ok=True)
    assert not path.exists()
    shutil.copyfile(src,path)
    assert digest(src)==digest(path)


def make():
    runtime.mkdir()
    take(here/"portable23.py","portable23.py")
    parent=Path(os.environ["FT_PARENT"])
    for f in sorted(parent.rglob("*")):
        if f.is_file():
            assert f.suffix in {".json",".pt",".npz",".py",".txt",".npy",".csv",".png",".mkv"},f.suffix
            take(f,"physon-followup/"+f.relative_to(parent).as_posix())
    for ver in (PRIMARY,RECOVERY,SENSOR,MATERIAL):
        prefix=f"bundles/{ver[:16]}/"
        entry="sources.json" if ver==PRIMARY else "manifest.json"
        meta=base/(prefix+entry)
        take(meta,prefix+entry,ver)
        for n,h in json.loads(meta.read_text()).items():
            take(base/(prefix+n),prefix+n,h)
    for folder,lock in (("test",TRIAL),("recovery",MOTION),("robust",CAMERA),("coverage",PAIR)):
        prefix=f"private/{folder}/"
        meta=base/(prefix+"lock.json")
        take(meta,prefix+"lock.json",lock)
        if folder=="test":
            prefix="private/weights/"
        for f,h in json.loads(meta.read_text())["weights"].items():
            take(base/(prefix+f),prefix+f,h)
    inputs=base/"records/kit_inputs"
    assert (inputs/"rc").read_text().strip()=="0"
    index=json.loads((inputs/"inputs.json").read_text())
    take(inputs/"inputs.json","inputs/inputs.json")
    for entry in index["named"].values():
        take(inputs/entry["file"],"inputs/"+entry["file"],entry["sha"])
    for f in ("state.npz","uninterrupted.npz"):
        take(base/"records/example23"/f,"inputs/"+f)
    files={p.relative_to(runtime).as_posix():digest(p) for p in sorted(runtime.rglob("*")) if p.is_file()}
    assert len([k for k in files if k.endswith(".pt")])==296
    (runtime/"inventory.json").write_text(json.dumps(files,sort_keys=True,indent=2)+"\n",encoding="utf8")
    target=out/"physon-ft21-23-runtime.zip"
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as f:
        for p in sorted(runtime.rglob("*")):
            if p.is_file():
                f.write(p,p.relative_to(out).as_posix())
    with zipfile.ZipFile(target) as f:
        assert f.testzip() is None
    print("INVENTORY",len(files),digest(target),target.stat().st_size,flush=True)


if __name__=="__main__":
    make()
