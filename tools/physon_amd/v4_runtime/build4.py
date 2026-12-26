"""Publish only immutable runtime sources, standalone weights and synthetic causal examples."""
from pathlib import Path
import zipfile
import os
import json
import hashlib
import shutil
import numpy as np
import torch

FT,FS,FW,WS,FV,VS,W,S=[Path(os.environ[k]) for k in ("FT","FS","FW","WS","FV","VS","W","S")]
ENGINE=("world4.py","physics4.py","transformer4.py")
SEALED=("7f2049f52de49b7aa8184ca3dd5e638fac78e3fd1d004f6f468b978ab9cb9254",
        "a471e573786758f9f1499c539a4d43293acb9c7c2ff24297b3ed059c1b3b4ed8",
        "982a37ef1e511a9900a470be10551edbef87a24dfaa0f015116ad2e19e1ab7d1")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write_json(p,obj):
    with p.open("x",encoding="utf8") as stream:
        json.dump(obj,stream,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")


def build_package():
    torch.set_num_threads(2)
    from core32 import Mesh
    from teacher32 import Reference
    refs=[FT/"records/frozen.json",FW/"records/frozen.json",FV/"records/lock.json"]
    assert tuple(sha(f) for f in refs)==SEALED
    first,second,third=[read(f) for f in refs]
    root=S/"physon-ft"
    root.mkdir()
    lib=root/"engine"
    lib.mkdir()
    (root/"weights").mkdir()
    for file in ENGINE:
        src=FT/"src"/file
        assert sha(src)==first["programs"]["src/"+file]
        shutil.copyfile(src,lib/file)
    geom=Path(os.environ["P32"])/"src/core32.py"
    assert sha(geom)==read(geom.parents[1]/"records/freeze.json")["programs"]["src/core32.py"]
    # Include the geometry class, without any path or legacy model dependency.
    text=geom.read_text(encoding="utf8")
    body=text[text.index("class Mesh:"):]
    start=body.index("        if raw is None:")
    end=body.index("        self.device=",start)
    body=body[:start]+'        if raw is None: raise ValueError("A fixed geometry is required")\n'+body[end:]
    header='"""Immutable mesh and geometry extracted from core32, sha256 '+sha(geom)+'."""\nimport torch\nimport numpy as np\nN,E,EARLY,LATE=1600,15130,76,128\n\n'
    (lib/"core32.py").write_text(header+body,encoding="utf8")
    compile(header+body,str(lib/"core32.py"),"exec")
    shutil.copyfile(W/"src/predict_ft.py",root/"predict_ft.py")
    shutil.copyfile(W/"src/instructions.txt",root/"README.txt")
    geo=Path(os.environ["R"])/"amd_v03_p0/data_v4/scene_0000.npz"
    with np.load(geo,allow_pickle=False) as src:
        raw={k:src[k] for k in ("x0","src","dst","rest")}
    np.savez_compressed(root/"mesh.npz",**raw)
    m=Mesh("cpu",raw)
    # A separate published synthetic fixture. The unobserved future is never written to the package.
    opts=dict(strain_rates=np.array([.079],np.float32),ramp_times=np.array([4.7],np.float32),
              load_modes=np.array([0]),notch_xs=[1.],notch_ys=[.51],notch_lens=[.33],notch_angles=[.23],
              stiffness_scales=[1.02],crit_scales=[.735])
    y=Reference(m).simulate_batch([4302026],**opts)
    for at in (76,128):
        seen=y["first"].clone()
        seen[seen>at]=257
        np.savez_compressed(root/f"example_{at//4}.npz",x=y["x"][:,:at+1:4].numpy(),
                            damage=y["damage"][:,:at+1:4].numpy(),first=seen.numpy(),
                            **{k:y[k].numpy() for k in ("rate","ramp","A")})
    del y
    controls={"ft1":{},"ft2":{}}
    for seed in range(101,117):
        for name,storage,lock,file,task in (
            ("ft1",FS,first,f"fit_C_{seed}.pt",FT/f"records/fit-eval/validateC_{seed}.json"),
            ("ft2",WS,second,f"refit_STE_{seed}.pt",FW/f"records/refit-eval/devSTE_{seed}.json")):
            path=storage/"models"/file
            assert sha(path)==lock["weights"][file]
            relative=str(task.relative_to(task.parents[1]))
            assert sha(task)==lock["policies"][relative]
            deployed=read(task)["result"]
            assert deployed["weights"]==sha(path)
            controls[name][str(seed)]=deployed["controls"]
            shutil.copyfile(path,root/"weights"/f"{name}_{seed}.pt")
    files={str(f.relative_to(root)):sha(f) for f in root.rglob("*") if f.is_file()}
    write_json(root/"manifest.json",dict(schema="physon-ft-v0.4",seals=SEALED,files=files,controls=controls,
                                       default_stage="ft2",default_seed=101,fixture="synthetic-prefix-4302026"))
    package=S/"physon-ft-v0.4.zip"
    with zipfile.ZipFile(package,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                assert f.name=="manifest.json" or str(f.relative_to(root)) in files
                archive.write(f,"physon-ft/"+str(f.relative_to(root)))
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None and len(archive.namelist())==len(files)+1
    return dict(name=package.name,size=package.stat().st_size,sha=sha(package),manifest=sha(root/"manifest.json"),
                files=files,n_models=32)


def full_archive():
    target=S/"FT-training-checkpoints.zip"
    manifest={}
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for folder,storage,record,idx in (("ft1",FS,FT/"records/frozen.json",0),
                                           ("ft2",WS,FW/"records/frozen.json",1),
                                           ("controls",VS,FV/"records/lock.json",2)):
            assert sha(record)==SEALED[idx]
            z.write(record,folder+"/lock.json")
            for name,h in read(record)["weights"].items():
                assert Path(name).name==name and name.endswith(".pt")
                f=storage/"models"/name
                assert sha(f)==h
                manifest[folder+"/"+name]=h
                z.write(f,folder+"/"+name)
    assert len(manifest)==84
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name,h in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==h
    return dict(name=target.name,size=target.stat().st_size,sha=sha(target),models=manifest)


if __name__=="__main__":
    runtime=build_package()
    full=full_archive()
    published=dict(package=runtime,backup=full,pins=SEALED,script=sha(Path(__file__)))
    write_json(W/"records/package.json",published)
    write_json(S/"checksums.json",published)
    for row in (runtime,full):
        print(row["name"],row["size"],row["sha"],flush=True)
