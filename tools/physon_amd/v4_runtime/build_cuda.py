"""Publish an additional CUDA-specific bundle without editing the portable one."""
from build4 import S,W,sha,read,write_json,Path,shutil,zipfile

FA=W.parent/"physon-v04-fast-20261226"
FM=W.parent/"physon-v04-memory-20261226"
STAGES=(FA/"records/fast.json",FM/"records/lock.json")
PINS=("7ed5e58f272eb4c8e733c66d3b7c5048ec249117d5143718aac53dcf7752af6e",
      "f00cd568c342e6f1e9e3b06fa791fd983c1e68df0d3e05b5cc6ecfc292419543")
PORTABLE="d76e7b652dc3c1380a0983e7dad19e8fb37413111c17cce7986a31aaaf80f461"


def build():
    standard=S/"physon-ft"
    original=read(W/"records/package.json")["package"]
    assert original["sha"]==sha(S/original["name"])==PORTABLE
    assert sha(standard/"manifest.json")==original["manifest"]
    bundle=read(standard/"manifest.json")
    assert bundle["files"]==original["files"]
    assert tuple(sha(p) for p in STAGES)==PINS
    fast,mem=map(read,STAGES)
    assert mem["prior"]==PINS[0] and fast["config"]==mem["config"]
    for stage in (FA,FM):
        test=read(stage/"records/tables/summary.json")
        assert test["approved"] and test["comparisons"]==test["identical"]
    assert test["cost64"] and mem["option"]=="decoder16"
    env=read(FA/"records/profile/traceFT_101.json")
    config=dict(configuration=fast["config"],batch64=mem["option"],seals=PINS,
                environment=[env["device"],env["torch"],env["cuda"],env["result"]["triton"]])
    root=S/"physon-ft-cuda"
    root.mkdir()
    (root/"engine").mkdir()
    (root/"weights").mkdir()
    for name,h in original["files"].items():
        assert sha(standard/name)==h and (root/name).resolve().is_relative_to(root)
        shutil.copyfile(standard/name,root/name)
    for stage,k,name in ((FA,"scripts","fused4.py"),(FA,"scripts","fast_impl.py"),(FM,"programs","chunked.py"),
                         (FA,"scripts","compare_fast.py")):
        path=stage/"src"/name
        assert sha(path)==(fast if stage==FA else mem)[k]["src/"+name]
        dst=root/"engine"/name
        if name=="compare_fast.py":
            t=path.read_text(encoding="utf8")
            fragment="import torch\n\n\n"+t[t.index("def regular_scores("):t.index("def micro(")].rstrip()+"\n"
            compile(fragment,str(dst),"exec")
            dst.write_text(fragment,encoding="utf8")
        else:
            shutil.copyfile(path,dst)
    for name in ("predict_cuda.py","CUDA.txt"):
        shutil.copyfile(W/"src"/name,root/name)
    files={str(p.relative_to(root)):sha(p) for p in root.rglob("*") if p.is_file()}
    assert len(files)==len(original["files"])+6
    bundle.update(files=files,acceleration=config)
    write_json(root/"manifest.json",bundle)
    package=S/"physon-ft-v0.4-cuda.zip"
    with zipfile.ZipFile(package,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in sorted([*files,"manifest.json"]):
            z.write(root/name,root.name+"/"+name)
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)+1
    index=dict(name=package.name,size=package.stat().st_size,sha=sha(package),manifest=sha(root/"manifest.json"),
               files=files,portable=PORTABLE,script=sha(Path(__file__)),acceleration=config)
    write_json(W/"records/package-cuda.json",index)
    print(package.name,index["size"],index["sha"],flush=True)


if __name__=="__main__":
    build()
