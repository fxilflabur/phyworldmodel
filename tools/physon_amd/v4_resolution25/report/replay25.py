"""Run a cleanly extracted release on CPU and verify both its physical and history boundaries."""
from pathlib import Path
import sys
import os
import json
import platform
import zipfile
import hashlib
import time
import numpy as np
import torch


def delta(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.abs(a.astype("float64")-b.astype("float64")).max())


def compare(target,other):
    return dict(maxima={k:delta(target[k],other[k]) for k in ("x","v","first")},
                first_mismatches=int((target["first"]!=other["first"]).sum()))


@torch.no_grad()
def main(folder,archive):
    start = time.monotonic()
    torch.set_num_threads(2)
    release = folder/"restore/FT25"
    sys.path.insert(0,str(release))
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from portable_m import models,forecast,check
    from common import load,save,sha,numpy,runtime
    import state25
    check()
    raw = folder/"fetch/latest/records"
    audit = dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
                 archive=sha(archive/"FT25-offline.zip"))
    with zipfile.ZipFile(archive/"FT25-offline.zip") as z:
        for name in z.namelist():
            assert hashlib.sha256(z.read(name)).hexdigest()==sha(release.parent/name)
        audit["entries"] = len(z.namelist())
    base = runtime(101,"cpu")
    net = state25.model(101,"cpu")
    main_scores = {}
    for kind in ("qa","base","long"):
        state = load(release/"examples"/(kind+".npz"))
        y = state25.resume(base,net,state)
        expected = load(raw/"qa1/qa-future.npz" if kind=="qa" else raw/("show_"+kind)/"D.npz")
        other = expected if kind=="qa" else {k:expected["loaded_"+k] for k in ("x","v","first")}
        item = compare(y,other)
        item["n"] = len(state["state_x"])
        item["residual"] = float(y["residual"].max())
        if kind=="qa":
            item["remote_cpu"]=compare(load(raw/"cpucheck/cpu.npz"),other)
        else:
            free = state25.resume(base,net,state,True)
            item["free"]=compare(free,{k:expected["free_"+k] for k in ("x","v","first")})
        main_scores[kind]=item
    audit["primary"] = main_scores
    app,operator = models(101)
    from bridge25 import restore80
    from checkpoint24 import exchange
    from transfer20 import checksum
    bridge = {}
    for kind in ("trio","quad","long"):
        prefix = release/"examples/multi"
        rec = load(prefix/(kind+"_state.npz"))
        hist = load(prefix/(kind+"_history.npz"))
        name = "show_"+kind
        expected = load(raw/"mshow"/(name+"_future.npz"))
        pred = forecast(app,operator,rec,hist)
        base_out = forecast(app,operator,rec,hist,baseline=True)
        free = forecast(app,operator,rec,hist,free=True)
        k = rec["p_materials"].shape[1]
        order = torch.arange(k-1,-1,-1).expand(len(rec["p_x"]),-1)
        rec2 = exchange(app,rec,order)
        # A history for the old vocabulary must fail until the verified relabeling has also
        # been explicitly associated with the new checkpoint.
        try:
            forecast(app,operator,rec2,hist)
        except ValueError as exc:
            if "causal history" not in str(exc):
                raise
        else:
            raise RuntimeError("unmatched vocabulary and motion history accepted")
        alt = dict(hist,source=rec2["digest"].copy())
        alt["digest"] = np.array(checksum(alt))
        renamed = forecast(app,operator,rec2,alt)
        same = {key:torch.equal(v,renamed[key]) if torch.is_tensor(v) else v==renamed[key] for key,v in pred.items()}
        cpu = {key:numpy(pred[key]) for key in ("x","v","first")}
        item = compare(cpu,expected)
        item.update(free_position=delta(numpy(free["x"]),expected["free"]),
                    order_equal=sum(same.values()),fields=len(same),mismatched_history_rejected=True,
                    n=len(rec["p_x"]),materials=k,residual=float(pred["residual"].max()))
        assert all(same.values()) and int(pred["violations"].sum())==0
        bridge[kind]=item
        package = dict(table=rec["p_materials"],prob=rec["z_prob"],shell=rec["p_shell"],
                       initial=rec["p_x"],renamed_table=rec2["p_materials"],renamed_prob=rec2["z_prob"],
                       renamed_shell=rec2["p_shell"],order=order)
        for key in ("a","b","rest","parent","core","old","after","ids"):
            package[key]=pred[key]
        for arm,output in (("B",base_out),("M",pred),("R",renamed)):
            for key in ("state_x","x","first","anchor"):
                package[arm+"_"+key]=output[key]
        save(folder/("cpu-bridge-"+kind+".npz"),package)
    audit["multi"]=bridge
    audit["seconds"]=time.monotonic()-start
    (archive/"CPU-audit.json").write_bytes((json.dumps(audit,indent=2,sort_keys=True)+"\n").encode())
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
