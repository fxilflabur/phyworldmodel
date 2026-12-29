"""Independent NumPy recomputation for the four-seed material experiment."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import verify25 as v
from multi.stage_m import sources

LOCK = "67995006ebdf30ca68c79eb60db2c3c94622a392d15bc971cb68a3875dce9b16"
SEEDS = [101,102,103,104]
ARMS = "BCMVE"


def summary(data,mode):
    x = {k:y for k,y in data.items() if not k.startswith("R_")}
    v.valid(x,ARMS)
    for key in "MV":
        assert max(float(x[key+"_"+p].max()) for p in v.CONSERVED)<2.e-6
        for z in ("old","old_match","old_mid"):
            assert np.array_equal(x[key+"_"+z],x["B_"+z])
    avg = v.averages(x,ARMS)
    stronger = min("BC",key=lambda k:avg[k]["position"])
    b,m = avg[stronger],avg["M"]
    keys = [k+"_position" for k in ARMS]+[k+"_"+z for k in "BCM" for z in ("response","free","new","new_match")]+["M_new_ref"]
    rep = v.bootstrap(keys,x,["trio","long"].index(mode),seed=2026122955)
    best = rep["B_position"]<rep["C_position"]
    def base(z):
        return np.where(best,rep["B_"+z],rep["C_"+z])
    ci = {z:v.interval(1.-rep["M_"+z]/base(z)) for z in ("position","response","free")}
    ci["vs_V"] = v.interval(1.-rep["M_position"]/rep["V_position"])
    ci["ratio_E"] = v.interval(rep["M_position"]/rep["E_position"])
    ci["new_f1"] = v.interval(2.*rep["M_new_match"]/np.maximum(1.e-15,rep["M_new"]+rep["M_new_ref"])
                            -2.*base("new_match")/np.maximum(1.e-15,base("new")+rep["M_new_ref"]))
    effect = {z:1.-m[z]/b[z] for z in ("position","response","free")}
    subset = lambda k:x[k+"_position"].mean((1,2))
    wins = int((subset("M")<np.minimum(subset("B"),subset("C"))).sum())
    gains = m["new_f1"]-b["new_f1"]
    changes = {k[2:]:float(y.max()) for k,y in data.items() if k.startswith("R_")}
    order_ok = (max(changes["hard"],changes["old_change"],changes["loaded_first"],changes["free_first"])==0.
                and changes["composition"]<=2.e-6 and max(changes["position"],changes["free"])<=1.e-5)
    improved = (wins>=3 and effect["position"]>=.1 and ci["position"][0]>0.
                and min(effect["response"],effect["free"])>=-.05 and gains>=-.02 and order_ok)
    return dict(averages=avg,comparison=dict(strong=stronger,interval=ci,seed_wins=wins,relative=effect,
           new_f1=gains,ratio_E=m["position"]/avg["E"]["position"],vs_V=1.-m["position"]/avg["V"]["position"],
           attention_gain=ci["vs_V"][0]>0.,order_ok=order_ok,maxima=changes,improved=improved))


def check(folder,build=None):
    lock = v.read(folder/"lock.json")
    assert v.sha(folder/"lock.json")==LOCK and lock["seeds"]==SEEDS
    assert lock["parents"][1]==v.LOCK and lock["bootstrap"]==[2026122955,50000]
    assert lock["arms"]==ARMS and lock["families"]=={"trio":64,"long":64}
    actual = sources()
    assert {k:v.digest(d) for k,d in actual.items() if k!="multi.json"}==lock["sources"]
    if build:
        from publish25 import output
        catalog = {}
    else:
        catalog = v.read(folder/"manifest.json")
    for mode in ("trio","long"):
        target = folder/(mode+".csv.gz")
        if build:
            parent = build/"private/multi/test"
            src = parent/("test_"+mode+".npz")
            info = v.read(src.with_suffix(".json"))
            assert info["sha"]==v.sha(src)
            with np.load(src,allow_pickle=False) as z:
                q = {k.replace("perm_","R_"):z[k].reshape(4,64,2) for k in z.files}
            if not target.exists():
                v.write_table(target,ARMS+"R",SEEDS,q)
            catalog[mode] = dict(sha=v.sha(target),receipt=info)
        r = catalog[mode]["receipt"]
        assert r["start"]==lock["starts"]["test"] and r["mode"]==mode and r["families"]==64
        assert r["seeds"]==SEEDS and r["faults"]==0 and r["residual"]<2.e-5
        data = v.read_table(target,64,catalog[mode]["sha"],SEEDS)
        out = summary(data,mode)
        v.close(out["comparison"]["maxima"],r["maxdiff"])
        result = folder/(mode+".json")
        if build:
            output(result,out)
        else:
            v.close(out,v.read(result))
        c = out["comparison"]
        print("FT25M",mode,"gain",c["relative"]["position"],"vs V",c["vs_V"],
              "order",c["order_ok"],"improved",c["improved"],"set gain",c["attention_gain"])
    if build:
        output(folder/"manifest.json",catalog)


if __name__=="__main__":
    check(v.ROOT/"multi",Path(sys.argv[1]) if len(sys.argv)>1 else None)
