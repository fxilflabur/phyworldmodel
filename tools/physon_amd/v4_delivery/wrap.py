"""Aggregate the two sets of signed synthetic cases. No official scene in this ZIP."""
from finalize import W,S,R,KIT,save,read,digest,Path
import zipfile
import hashlib


def main():
    base=read(KIT/"records/examples.json")
    assert digest(S/base["name"])==base["sha"]
    files={}
    for n in (8,9):
        row=read(R/f"qa/fix{n}_101.json")["result"]
        for name,h in row["examples"].items():
            path=W/(name+".npz")
            assert digest(path)==h
            files["ft"+str(n)+"/"+path.name]=path
    assert len(files)==3
    target=S/"physon-ft8-10-examples.zip"
    index=dict(base["files"])
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_STORED) as z:
        with zipfile.ZipFile(S/base["name"]) as old:
            for key,h in base["files"].items():
                content=old.read("examples/"+key)
                assert hashlib.sha256(content).hexdigest()==h
                z.writestr("examples/"+key,content)
        for key,path in files.items():
            z.write(path,"examples/"+key)
            index[key]=digest(path)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and len(z.namelist())==20
    save(R/"examples.json",dict(name=target.name,size=target.stat().st_size,sha=digest(target),
         files=index,previous=base["sha"],script=digest(Path(__file__))))
    print("VERIFIED",target.name,target.stat().st_size,digest(target),flush=True)


if __name__=="__main__":
    main()
