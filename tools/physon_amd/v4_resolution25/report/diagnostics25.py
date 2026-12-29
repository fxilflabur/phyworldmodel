"""Paired factorial intervention effects. This is separate from the preregistered main gates."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import verify25 as v

DIAGNOSTIC = "fe6d5c1c4afb42fe954704a3f0bb9e36ffdb30d5456d3bbc3bb1f33c41c8e3ea"
ARMS = "DEHJKLMNOP"
EFFECTS = {"topology_history":("J","E"),"global_projection":("L","E"),"history":("J","K"),
           "projectile":("H","P"),"local_constraints":("P","M"),"learned_local":("D","N"),
           "extra_breaks":("O","M"),"motion":("D","H"),"coupled_total":("M","E"),
           "topology_after_projection":("M","L"),"global_under_old_topology":("M","J")}


def plan():
    path = v.ROOT/"diagnostic.json"
    assert v.sha(path)==DIAGNOSTIC
    obj = v.read(path)
    assert obj["primary_lock"]==v.LOCK and obj["arms"]==ARMS
    assert obj["panels"]=={"base":128,"long":128} and obj["split"]=="stress"
    for key,expected in obj["sources"].items():
        source = v.HERE/"diagnostics"/key if key.endswith(".py") else v.HERE.parents[2]/"docs"/key
        assert v.digest(source.read_bytes().replace(b"\r\n",b"\n"))==expected
    return obj


def summarize(data,kind):
    v.valid(data,ARMS)
    for k in "HJKMNP":
        for measure in ("old","old_match","old_mid"):
            assert np.array_equal(data["D_"+measure],data[k+"_"+measure])
    for k in "LMNOP":
        assert max(data[k+"_"+m].max() for m in v.CONSERVED)<=2.e-6
    assert (data["O_old"]>=data["M_old"]).all()
    for measure in ("old","old_match","old_mid"):
        assert (data["L_"+measure]==data["E_"+measure]).all()
    keys = [k+"_position" for k in ARMS]
    rep = v.bootstrap(keys,data,200+["base","long"].index(kind))
    position = {k:rep[k+"_position"] for k in ARMS}
    avg = v.averages(data,ARMS)
    effects = {}
    for effect,(first,last) in EFFECTS.items():
        point = avg[first]["position"]-avg[last]["position"]
        effects[effect] = dict(value=point,interval=v.interval(position[first]-position[last]))
    raw = [avg[k]["position"] for k in "MJLE"]
    interaction = raw[0]-raw[1]-raw[2]+raw[3]
    ci = v.interval(position["M"]-position["J"]-position["L"]+position["E"])
    effects["interaction"] = dict(value=interaction,interval=ci)
    # J exactly inherits E's velocities. The weighted reverse triangle inequality
    # bounds the instantaneous relative velocity mismatch for any K-preserving lift.
    coarse_k = data["J_source_k"]
    jump = data["J_delta_k"]
    assert np.all(coarse_k+jump>0)
    lower = np.abs(np.sqrt(coarse_k/(coarse_k+jump))-1.)
    velocity_bound = dict(higher=int((jump>0).sum()),entries=int(jump.size),
                          mean=float(lower.mean()),p95=float(np.quantile(lower,.95)))
    return dict(averages=avg,effects=effects,velocity_bound=velocity_bound)


def check(folder,build=None):
    meta = plan()
    if build:
        from publish25 import export, output
        catalog = {}
    else:
        catalog = v.read(folder/"diagnostic-manifest.json")
    for kind,n in meta["panels"].items():
        panel = "stress_"+kind
        if build:
            catalog[panel] = export(build/"private/diagnostic",panel,ARMS,n,folder)
        info = catalog[panel]
        assert info["families"]==n and len(info["batches"])==n//64
        for i,row in enumerate(info["batches"]):
            assert row["start"]==i*64 and row["panel"]==kind and row["split"]=="stress"
            assert row["seeds"]==v.SEEDS and row["faults"]==0 and row["residual"]<=2.e-5
        data = v.read_table(folder/"scores"/(panel+".csv.gz"),n,info["sha"])
        result = summarize(data,kind)
        file = folder/"summary"/(panel+".json")
        if build:
            output(file,result)
        else:
            v.close(result,v.read(file))
        print(panel,n,{k:round(m["position"],7) for k,m in result["averages"].items()})
    if build:
        output(folder/"diagnostic-manifest.json",catalog)


if __name__=="__main__":
    check(v.ROOT,Path(sys.argv[1]) if len(sys.argv)>1 else None)
