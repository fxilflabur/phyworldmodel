"""Package the eight risk networks as an offline extension to the base FT26 release."""
from pathlib import Path
import argparse
import json
import shutil
import zipfile
from auditS import HERE,LOCK,sha,read,sha_normalized


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    assert not args.out.exists() and (args.base/"code/portable26.py").exists()
    target=args.base/"extension"
    target.mkdir(exist_ok=False)
    seal=args.evidence/"seal.json"
    assert sha(seal)==LOCK
    d=read(seal)
    shutil.copyfile(seal,target/"seal.json")
    for name in ("riskS.py","ruleS.py","featuresS.py"):
        assert sha_normalized(HERE/name)==d["source"][name]
        (target/name).write_bytes((HERE/name).read_bytes().replace(b"\r\n",b"\n"))
    shutil.copyfile(HERE/"portableS.py",target/"portableS.py")
    for name,digest in d["weights"].items():
        f=args.evidence/"weights"/name
        assert sha(f)==digest
        shutil.copyfile(f,target/name)
    catalog={f.name:sha(f) for f in sorted(target.iterdir())}
    (target/"extension.json").write_text(json.dumps(catalog,indent=2,sort_keys=True)+"\n",encoding="utf8")
    with zipfile.ZipFile(args.out,"x",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(target.iterdir()):
            z.write(f,f.relative_to(args.base.parent).as_posix())
    print(args.out.name,len(catalog),sha(args.out))


if __name__=="__main__":
    main()
