"""Audit the prepared FT24 run in place. Only produces a private archive, never a Git artifact."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED
import tarfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def main():
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    checked={}
    def confirm(path,digest):
        buf=path.read_bytes()
        assert sha(buf)==digest, path
        checked[path.as_posix()]=[len(buf),digest]
    for year,key in (("primary","training"),("revision","revision")):
        lock=read(Path("private",year+".json"))
        fp=Path("data",key+".json")
        confirm(fp,lock["training"])
        for part,rows in read(fp)["items"].items():
            for row in rows:
                assert part==row["stage"]
                confirm(fp.parent/part/row["file"],row["sha"])
        for name,val in lock["weights"].items():
            confirm(Path("private",name),val)
    for tag in ("main24b","r24_score","aliases","alias_trio_c","illustrations","bridge_final","precision_final"):
        for receipt in Path("records",tag).glob("ok-*.json"):
            row=read(receipt)["result"]
            if tag in ("bridge_final","precision_final"):
                sub="transfer" if tag=="bridge_final" else "precision"
                confirm(Path("products",sub,row["file"]),row["sha"])
            elif "stage" in row:
                confirm(Path("products",row["stage"],row["name"]),row["sha"])
            elif tag=="illustrations":
                if "file" in row:
                    confirm(Path("products/samples",row["file"]),row["hash"])
            else:
                confirm(Path("products/catalog",row["file"]),row["sha"])
    keep=[]
    for p in Path("source").glob("e-*.tgz"):
        with tarfile.open(p,"r:gz") as tar:
            buf=tar.extractfile("manifest.json").read()
            assert sha(buf)[:16]==p.stem[2:]
            files=json.loads(buf)
            assert set(tar.getnames())=={"manifest.json",*files}
            for name,val in files.items():
                assert sha(tar.extractfile(name).read())==val
                confirm(Path("source",p.stem[2:],name),val)
        keep.append(p)
    for folder,pattern in (("data","*.json"),("records","**/*"),("private","*.json"),("products","*.txt"),
                           ("products","catalog/*.npz"),("products","confirmation/*.npz"),("products","repeat/*.npz"),
                           ("products","transfer/*.npz"),("products","precision/*.npz"),("products","*.json")):
        keep.extend(p for p in Path(folder).glob(pattern) if p.is_file())
    for p in Path("products/samples").glob("*.npz"):
        confirm(p,sha(p.read_bytes()))
    assert all(read(Path("records",t,"done.json"))["ok"] for t in ("precision_final","bridge_final","main24b","r24_score"))
    assert all(Path("products",t).is_file() for t in ("gpu_to_cpu.json","roundtrip.json","sum-check.json","stable-roundtrip.json"))
    assert len(list(Path("products").glob("stable_*.txt")))==16
    target=Path("products/FT24-evidence.zip")
    tally={}
    with ZipFile(target,"x",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(keep):
            buf=p.read_bytes()
            assert p.as_posix() not in tally and not p.is_symlink() and p.suffix in (".json",".npz",".tgz",".csv",".log",".txt")
            if p.name=="lease.json":
                r=json.loads(buf)
                for row in r["checks"]:
                    row.pop("uuid",None)
                buf=(json.dumps(r,sort_keys=True)+"\n").encode()
            z.writestr(p.as_posix(),buf)
            tally[p.as_posix()]=sha(buf)
        d=(json.dumps(checked,indent=2,sort_keys=True)+"\n").encode()
        z.writestr("verified.json",d)
        tally["verified.json"]=sha(d)
        z.writestr("inventory.json",json.dumps(tally,indent=2,sort_keys=True)+"\n")
    with ZipFile(target) as z:
        assert not z.testzip()
        assert all(sha(z.read(f))==v for f,v in tally.items())
    print(len(checked),sum(r[0] for r in checked.values()),len(tally),target.stat().st_size,sha(target.read_bytes()))


if __name__=="__main__":
    main()
