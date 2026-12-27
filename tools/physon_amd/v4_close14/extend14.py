"""Preserve the original predictive kit byte-for-byte and append the retest controller."""
import os
from pathlib import Path
import json
import hashlib
import zipfile
from gate32 import R,S,W,digest,read

BR,PACK=[Path(os.environ[k]) for k in ("BR","PACK")]
PARENT="e19295862d82ff3edf1fa86cbd97c5e421fc46c469d9ec3bd3b44122156e62ba"
SEAL="3913b222657972f190c6fccb3a6c0b9db589fadc6b17b9e336b0a03171e4c871"
BASE="8559326516ac003e97a8303516831bbae5a0339204a4b0e100b239388d3e32d4"


def save(f,z):
    with f.open("x",encoding="utf8") as out:
        json.dump(z,out,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")


def main():
    base=read(PACK/"records/package.json")
    original=S/base["name"]
    assert digest(original)==base["sha"]==BASE
    assert digest(BR/"records/lock.json")==SEAL
    lock=read(BR/"records/lock.json")
    assert lock["parent"]==base["meta"]["lock"]==PARENT
    for k,v in lock["programs"].items():
        assert digest(BR/k)==v
    files={"model/adjust14.py":BR/"src/adjust14.py","refined14.py":W/"src/refined14.py",
           "CONTROLS.txt":W/"src/CONTROLS.txt"}
    additions={k:digest(v) for k,v in files.items()}
    index=dict(seal=SEAL,parent=PARENT,options=lock["settings"],files=dict(additions,**{"manifest.json":base["manifest"]}))
    extra=W/"controls.json"
    save(extra,index)
    files["controls.json"]=extra
    target=S/"physon-ft11-14-complete.zip"
    prefix="physon-fusion/"
    with zipfile.ZipFile(original) as src,zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for key,h in dict(base["meta"]["files"],**{"manifest.json":base["manifest"]}).items():
            content=src.read(prefix+key)
            assert hashlib.sha256(content).hexdigest()==h
            z.writestr(prefix+key,content)
        for name,path in files.items():
            z.write(path,prefix+name)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())==430
    save(R/"package.json",dict(name=target.name,sha=digest(target),size=target.stat().st_size,index=index,previous=BASE,
                               manifest=digest(extra),program=digest(Path(__file__))))
    print("COMPLETE",target.name,target.stat().st_size,digest(target))


if __name__=="__main__":
    main()
