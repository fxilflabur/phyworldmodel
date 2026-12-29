"""Build a private CPU release without training labels, test panels or secret configuration."""
from pathlib import Path
import json
import zipfile
import hashlib
import argparse
import shutil
import numpy as np
from verify26 import SEAL,sha,HERE,read


def checksum(fields):
    h=hashlib.sha256()
    for k,v in sorted(fields.items()):
        if k=="digest":
            continue
        x=np.ascontiguousarray(v)
        h.update((k+str(x.dtype)+str(x.shape)).encode("ascii"))
        h.update(x.tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("parent",type=Path)
    p.add_argument("target",type=Path)
    args=p.parse_args()
    source=args.evidence
    target=args.target
    meta=read(source/"seal.json")
    assert sha(source/"seal.json")==SEAL and sha(args.parent)==meta["parent"]
    target.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(args.parent) as f:
        for name in f.namelist():
            assert (target/name).resolve().is_relative_to(target.resolve())
        f.extractall(target)
    (target/"code").mkdir()
    for name,digest in meta["files"].items():
        if name.endswith(".py") and name not in ("acquire26.py","check26.py","prepare26.py","run26.py",
                                                "scores26.py","seal26.py","smoke26.py","tune26.py"):
            path=target/"code"/name
            content=(HERE/name).read_bytes().replace(b"\r\n",b"\n")
            assert hashlib.sha256(content).hexdigest()==digest
            path.write_bytes(content)
    shutil.copyfile(HERE/"portable26.py",target/"code"/"portable26.py")
    for key,folder in (("first","models26"),("next","models26b")):
        (target/folder).mkdir()
        for name,digest in meta["weights"][key].items():
            f=source/folder/name
            assert sha(f)==digest
            shutil.copyfile(f,target/folder/name)
    shutil.copyfile(source/"seal.json",target/"seal.json")
    shutil.copyfile(source/"show"/"inputs.npz",target/"inputs.npz")
    with np.load(source/"show"/"bank.npz",allow_pickle=False) as f:
        core={k:f[k] for k in f.files}
    assert str(core["digest"])==checksum(core)
    selected=read(source/"show"/"selection.json")["decision"]
    core.update(decision=np.array(selected,dtype=np.int64),parent=core["digest"])
    core["digest"]=np.array(checksum(core))
    np.savez_compressed(target/"snapshot.npz",**core)
    names={f.relative_to(target).as_posix():sha(f) for f in sorted(target.rglob("*")) if f.is_file()}
    (target/"inventory.json").write_text(json.dumps(names,sort_keys=True,indent=2)+"\n",encoding="utf8")
    out=target.with_suffix(".zip")
    with zipfile.ZipFile(out,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for f in sorted(target.rglob("*")):
            if f.is_file():
                archive.write(f,f.relative_to(target.parent).as_posix())
    print("Packed",out.name,len(names),sha(out))


if __name__=="__main__":
    main()
