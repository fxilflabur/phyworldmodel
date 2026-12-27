"""Bundle the two immutable releases with their method definitions and original reference receipts."""
from pathlib import Path
import hashlib
import json
import os
import zipfile
import shutil
from gate32 import W,S,R,digest,read
from package_wave import save

REV,SRV,KIT=[Path(os.environ[k]) for k in ("REV","SRV","KIT")]
RLOCK="aec6480ec64be47e9cd5a4ed98ebb098e2032b40b80f76ba4601eb94ef731bf8"
PACKAGE="9bc5240da823c17fcc6ab035e275c83ac23e2340a8877f901011b2735565674e"


def build():
    z=REV/"records/lock.json"
    assert digest(z)==RLOCK
    lock=read(z)
    for file,h in lock["programs"].items():
        assert digest(REV/file)==h
    base=read(KIT/"records/package.json")
    assert base["sha"]==PACKAGE==digest(S/base["name"]) and lock["parent"]==base["meta"]["lock"]
    folder=S/"physon-lab"
    folder.mkdir()
    with zipfile.ZipFile(S/base["name"]) as archive:
        for name in archive.namelist():
            target=(folder/Path(name).relative_to("physon-parallel")).resolve()
            assert target.is_relative_to(folder)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(archive.read(name))
    for name,h in base["meta"]["files"].items():
        assert digest(folder/name)==h
    assert digest(folder/"manifest.json")==base["manifest"]
    for name in ("revised.py","OBSERVATIONS.txt"):
        shutil.copyfile(W/"src"/name,folder/name)
    shutil.copyfile(REV/"src/revision8.py",folder/"model/revision8.py")
    files={k:digest(folder/k) for k in ("model/revision8.py","revised.py","manifest.json","OBSERVATIONS.txt")}
    record=dict(lock=RLOCK,base=lock["parent"],settings=lock["policy"],files=files)
    save(folder/"revision.json",record)
    final=S/"physon-ft8-10-final.zip"
    with zipfile.ZipFile(final,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                archive.write(file,"physon-lab/"+str(file.relative_to(folder)))
    with zipfile.ZipFile(final) as archive:
        assert not archive.testzip() and len(archive.namelist())==len(base["meta"]["files"])+5
    header=dict(name=final.name,size=final.stat().st_size,sha=digest(final),previous=PACKAGE,revision=digest(folder/"revision.json"),
                index=record,program=digest(Path(__file__)))
    save(R/"package.json",header)
    print("PUBLISHED",header["size"],header["sha"],flush=True)


def inventory():
    files={}
    panel=read(REV/"records/panel.json")
    assert panel["lock"]==RLOCK
    for k,v in panel["files"].items():
        files["data/"+k]=v["sha"]
    for j in range(16):
        name=f"mainR_{j}"
        q=read(REV/"records/score"/(name+".json"))["result"]
        assert q["panel"]==digest(REV/"records/panel.json")
        files["stats/"+name+".npz"]=q["hash"]
    size=0
    for k,h in files.items():
        assert digest(SRV/k)==h
        size+=(SRV/k).stat().st_size
    save(R/"inventory.json",dict(key=RLOCK,files=files,bytes=size,program=digest(Path(__file__))))
    print("AUDIT",len(files),size,flush=True)


if __name__=="__main__":
    inventory()
    build()
