"""Assemble the CPU runtime with the sealed FT24 checkpoint reader and FT25M models."""
from pathlib import Path
import sys,json
from package25 import (COMPONENTS,GUIDE,HERE,ROOT,sources,source_test,sha,read,digest,zip_content)
from multi25 import LOCK,SEEDS
from verify25 import LOCK as MAIN

INTRO = """# FT25 与 FT25M · 可离线接续的三维状态

在解压目录 FT25 内启动。推荐先运行 `python -B -X utf8 check_release.py` 验证所有文件摘要。仅使用 CPU，依赖 Python、NumPy 和 PyTorch。

## 多材料 FT25M

此入口从已经由真实 FT24 set 反演并向前积分的第 80 步存档继续。示例为种子 101，三材料基础、四材料基础、四材料加长分别为 trio、quad、long。每个样例有 4 个非计分试件。历史与主状态分开，绑定同一物体和模型。不同样例交叉拼装会被拒绝。

~~~powershell
python -B -X utf8 portable_m.py --state examples/multi/trio_state.npz --history examples/multi/trio_history.npz --output trio-loaded.npz
python -B -X utf8 portable_m.py --state examples/multi/long_state.npz --history examples/multi/long_history.npz --free --output long-free.npz
python -B -X utf8 portable_m.py --state examples/multi/quad_state.npz --history examples/multi/quad_history.npz --baseline --output quad-conservative.npz
~~~

默认采用时序与材料集合注意力版本 M，`--baseline` 只做守恒插值 B。原始 FT24 存档没有九帧运动历史，不能单独用于学习式 M。该接口使用已推断后验，不重新从相机生成后验。四个 M 和四个仅物性矩时序对照 V 权重均保留。实验没有证明 M 优于 V。两个部署入口都不要求评分参考或未来动作才能执行迁移。

"""


def bundle(folder,out):
    source_test()
    raw = folder/"fetch/latest"
    parent = folder/"FT25-runtime"
    meta = read(parent/"release.json")
    assert meta["primary"]==MAIN
    files = {}
    for name,h in meta["files"].items():
        f = parent/name
        assert sha(f)==h
        files[name]=f
    files["README.md"]=(INTRO+GUIDE.replace("# FT25 离线推演","## 原始二材料 FT25")).encode("utf8")
    adapter = raw/"private/adapter24"
    multi = read(ROOT/"multi/lock.json")
    assert sha(ROOT/"multi/lock.json")==LOCK and sha(adapter/"manifest.json")==multi["source24"]
    external = read(adapter/"manifest.json")
    for k in ("world24.py","checkpoint24.py","env24.py"):
        assert external[k]==sha(adapter/k)
        files["source/0c3d97929a31a2a1/"+k] = adapter/k
    for path in ("diagnostics/bridge25.py","multi/lift_m.py","multi/fields_m.py","multi/state_m.py"):
        f = HERE/path
        data = f.read_bytes().replace(b"\r\n",b"\n")
        assert multi["sources"][f.name]==digest(data)
        files[f.name] = data
    files["portable_m.py"] = HERE/"report/portable_m.py"
    files["private/multi/lock.json"] = ROOT/"multi/lock.json"
    broad = folder/"physon-continuity/private/coverage"
    coverage = read(broad/"lock.json")
    for s in SEEDS:
        for key in ("M","V","broad"):
            name = f"{key}_{s}.pt"
            path = broad/name if key=="broad" else raw/"private/multi"/name
            expected = coverage["weights"][name] if key=="broad" else multi["weights"][str(s)][key]
            assert sha(path)==expected
            files["private/multi/"+name] = path
    for mode in ("trio","quad","long"):
        for part in ("state","history"):
            name = mode+"_"+part+".npz"
            files["examples/multi/"+name] = raw/"records/mshow"/("show_"+name)
    hashes = {k:sha(v) if isinstance(v,Path) else digest(v) for k,v in sorted(files.items())}
    record = dict(model="FT25 + FT25M",primary=MAIN,multi=LOCK,files=hashes)
    files["release.json"] = (json.dumps(record,sort_keys=True,indent=2)+"\n").encode()
    zip_content(out/"FT25-offline.zip",{"FT25/"+k:v for k,v in files.items()})


if __name__=="__main__":
    bundle(Path(sys.argv[1]),Path(sys.argv[2]))
