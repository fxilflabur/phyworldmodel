"""Package one checked FT18–20 foundation, eight lift checkpoints and non-scoring examples."""
import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify25 import LOCK, sha,source_test,digest,HERE,ROOT,SEEDS,read
from stage25 import sources

RUNTIME = "FT25-runtime"
COMPONENTS = ("common.py","state25.py","model25.py","transfer25.py","predict25.py",
              "memory22.py","refine22.py","scenes.py","generators.py")

GUIDE = """# FT25 离线推演

从本目录启动。需要 Python、NumPy、PyTorch，默认只用 CPU。先核对文件摘要，再用独立展示集的第 80 步粗网格状态推演。请使用尚不存在的输出文件名。

~~~powershell
python -B -X utf8 check_release.py
python -B -X utf8 state25.py --input examples/base.npz --output base-loaded.npz
python -B -X utf8 state25.py --input examples/long.npz --free --output long-free.npz
~~~

每个档案是 16 个非计分试件的预测状态，含初始公开属性、FT19R 估计、旧伤、物理账本及九份额外运动历史。第 80 步由 FT25 Transformer 一次写回细网格，用质量加权约束投影，保持原位旧伤和撞击物状态。运动修正不读取真实细网格状态或未来动作。细分后再选择端面扭转和复合加载或自由演化。输出数组 x、v 前两维为试件、20 个时间采样，空间顺序为原目标、新中点、原撞击物。first 中 0 表示初始缺键，1–160 为首断时间，161 为仍存活。switch_ 前缀是切换瞬间的核算数据。

qa.npz 是 8 个独立开发试件的跨进程检查样例。权重摘要、输入摘要与物元编号不匹配时拒绝恢复。不同 PyTorch、设备及批量的浮点顺序有差异，不保证阈值附近一致。CPU 仅支持受测的研究部署。训练和研究报告在配套源码与证据中。不要用本包推断真实材料安全。
"""


def zip_content(destination,files):
    with zipfile.ZipFile(destination,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as writer:
        for key,item in sorted(files.items()):
            if not Path(key).is_relative_to(".") or ".." in Path(key).parts:
                raise ValueError(key)
            payload = item.read_bytes() if isinstance(item,Path) else item
            writer.writestr(key,payload)
    with zipfile.ZipFile(destination) as reader:
        assert reader.testzip() is None
        assert sorted(reader.namelist())==sorted(files)
    print(destination.name,len(files),destination.stat().st_size,sha(destination))


def runtime(folder,out):
    lock = source_test()
    parent = folder/"physon-continuity"/"physon-followup"
    assert sha(parent/"recheck.json")==lock["parent_manifest"]
    assert sha(parent/"revision20.py")==lock["base_rev"]
    data = read(parent/"recheck.json")["files"]
    package = {}
    for k,v in data.items():
        p = parent/k
        assert sha(p)==v
        package["physon-followup/"+k]=p
    package["physon-followup/recheck.json"]=parent/"recheck.json"
    stage = sources()
    package.update({name:stage[name] for name in COMPONENTS})
    package["check_release.py"]=HERE/"report/check_release.py"
    package["README.md"]=GUIDE.encode("utf8")
    raw = folder/"fetch/latest"
    for seed in SEEDS:
        path = raw/"private/weights"/f"lift_{seed}.pt"
        assert sha(path)==lock["weights"][str(seed)]
        for p in (path,path.with_suffix(".json")):
            package["private/weights/"+p.name]=p
    for kind in ("base","long"):
        package[f"examples/{kind}.npz"]=raw/"records"/("show_"+kind)/"input.npz"
    package["examples/qa.npz"]=raw/"records/qa1/qa-state.npz"
    assert "physon-followup/revision20.py" in package
    spec = {k:sha(v) if isinstance(v,Path) else digest(v) for k,v in sorted(package.items())}
    meta = dict(model="FT25",primary=LOCK,files=spec,seeds=SEEDS)
    package["release.json"]=(json.dumps(meta,indent=2,sort_keys=True)+"\n").encode()
    zip_content(out/(RUNTIME+".zip"),{RUNTIME+"/"+k:v for k,v in package.items()})


def evidence(folder,out):
    raw = folder/"fetch/latest"
    files = {}
    for directory in ("private","records"):
        for file in (raw/directory).rglob("*"):
            if file.is_file():
                if file.suffix in (".pt",".pth"):
                    continue
                files["FT25-evidence/"+file.relative_to(raw).as_posix()]=file
    for file in folder.glob("*.tar.gz"):
        with tarfile.open(file) as tar:
            assert all(item.isfile() and len(Path(item.name).parts)==1 for item in tar.getmembers())
        files["FT25-evidence/stages/"+file.name]=file
    for file in folder.glob("*.json"):
        files["FT25-evidence/queues/"+file.name]=file
    for file in folder.glob("cpu-bridge-*.npz"):
        files["FT25-evidence/checks/"+file.name]=file
    for name in ("examples.json","viewer-qa.json","viewer-multi-qa.json","CPU-audit.json"):
        files["FT25-evidence/checks/"+name]=out/name
    checks = {k:sha(p) for k,p in files.items()}
    files["FT25-evidence/SHA256SUMS"]=("".join(f"{v}  {k[14:]}\n" for k,v in sorted(checks.items()))).encode()
    zip_content(out/"FT25-private-evidence.zip",files)


if __name__=="__main__":
    {"runtime":runtime,"evidence":evidence}[sys.argv[1]](Path(sys.argv[2]),Path(sys.argv[3]))
