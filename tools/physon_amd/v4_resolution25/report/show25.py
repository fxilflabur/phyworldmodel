"""Build a dependency-free 3-D viewer directly from non-scoring simulation frames."""
from pathlib import Path
import base64
import json
import argparse
import numpy as np

CASES = ("base","long")
METHODS = ("reference","A","B","C","D","E","F","G","H","I")


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def blob(data,kind):
    return base64.b64encode(np.ascontiguousarray(data,dtype=kind)).decode("ascii")


def momentum(m,x,v):
    mass = m.astype("float64")[...,None]
    x = x.astype("float64")
    v = v.astype("float64")
    return [mass.sum(1), (mass*x).sum(1)/mass.sum(1), (mass*v).sum(1),
            (mass*np.cross(x,v)).sum(1),(.5*mass*v**2).sum((1,2))[:,None]]


def audit(raw,coarse,checkpoint):
    """Check every non-scoring example, using independent CPU arithmetic."""
    old = momentum(checkpoint["public_mass"],checkpoint["state_x"],checkpoint["state_v"])
    ref = raw["reference"]
    b,c = int(ref["source"]),int(ref["target"])
    result = {}
    for key,r in raw.items():
        for fld in ("a","b","parent","rest","mass","ids"):
            assert np.array_equal(r[fld],ref[fld])
        before = r["history"]
        for action in ("loaded","free"):
            assert np.array_equal(r[action+"_first"][before<=80],before[before<=80])
            assert np.isfinite(r[action+"_x"]).all()
        if key in ("reference","E"):
            continue
        assert np.array_equal(before,coarse["first"][:,r["parent"]])
        new = momentum(r["mass"],r["state_x"],r["state_v"])
        drift = [np.linalg.norm(a-d,axis=1) for a,d in zip(old,new)]
        drift[2] /= checkpoint["state_scale"]
        drift[3] /= checkpoint["state_scale"]*checkpoint["state_span"]
        drift[4] /= np.maximum(old[-1][:,0],1.)
        maxima = [float(d.max()) for d in drift]
        assert max(maxima[:4])<2.e-6
        if key!="A":
            assert maxima[4]<2.e-6
        assert np.array_equal(r["state_x"][:,c:],checkpoint["state_x"][:,b:])
        result[key] = dict(zip(["mass","center","linear","angular","kinetic"],maxima))
    return result


def build(raw_root,kind):
    folder = raw_root/"records"/("show_"+kind)
    raw = {key:load(folder/(key+".npz")) for key in METHODS}
    coarse = load(folder/"coarse.npz")
    frozen = load(folder/"input.npz")
    checks = audit(raw,coarse,frozen)
    summary = load(folder/f"show_{kind}_0.npz")
    ref = raw["reference"]
    old,new = int(ref["source"]),int(ref["target"])
    accepted = (summary["D_old"][0]>0)&(summary["D_old_ref"][0]>0)
    pool = np.flatnonzero(accepted)
    if len(pool)<3:
        pool = np.arange(len(accepted))
    gain = 1.-summary["D_position"][0]/summary["C_position"][0]
    ids = pool[np.argsort(gain[pool],kind="stable")]
    selected = [int(ids[len(ids)//2]),int(ids[0]),int(ids[-1])]
    graph = dict(old=old,new=new,n=ref["mass"].shape[1],a=blob(ref["a"],"<u2"),
                 b=blob(ref["b"],"<u2"),parent=blob(ref["parent"],"<u2"),
                 rest=blob(ref["rest"],"<f4"),eligible=int(len(ids)),samples=[])
    report = dict(samples=len(gain),eligible=int(len(ids)),ledger=checks,examples=[])
    for sid in selected:
        x0 = frozen["public_x"][sid]
        # Shared rigid transformation only. The three anchors are material grid axes.
        basis = x0[[25,5,1]]-x0[0]
        assert np.allclose(basis@basis.T,np.eye(3),atol=1.e-5)
        sample = dict(id=sid,gain=float(gain[sid]),methods={})
        item = dict(id=sid,gain=float(gain[sid]),scores={})
        for key,r in raw.items():
            out = {}
            for action in ("loaded","free"):
                x = np.concatenate((r["state_x"][sid,None],r[action+"_x"][sid]),0)
                expected = np.concatenate((ref["state_x"][sid,None],ref[action+"_x"][sid]),0)
                error = np.linalg.norm(x[:,:old]-expected[:,:old],axis=-1).mean(1)
                assert error.shape==(21,)
                if key!="reference":
                    field = "position" if action=="loaded" else "free"
                    np.testing.assert_allclose(error[1:].mean(),summary[f"{key}_{field}"][0,sid],rtol=4.e-5)
                out[action] = dict(x=blob(x@basis.T,"<f4"),first=blob(r[action+"_first"][sid],"u1"),
                                   error=[float(e) for e in error])
                if action=="loaded":
                    item["scores"][key]=float(error[1:].mean())
            sample["methods"][key]=out
        graph["samples"].append(sample)
        report["examples"].append(item)
    return graph,report


def main(raw,output):
    scenes = {}
    checks = {}
    for kind in CASES:
        scenes[kind],checks[kind] = build(raw,kind)
    markup = Path(__file__).with_name("viewer25.html").read_text(encoding="utf8")
    assert markup.count("__SCENES__")==1
    text = markup.replace("__SCENES__",json.dumps(scenes,separators=(",",":"),allow_nan=False))
    output.mkdir(parents=True,exist_ok=True)
    (output/"FT25-lab.html").write_bytes(text.encode("utf8"))
    (output/"examples.json").write_bytes((json.dumps(checks,indent=2,sort_keys=True)+"\n").encode())
    print("HTML",len(text),"bytes",[(k,v["eligible"]) for k,v in checks.items()])


if __name__=="__main__":
    opts = argparse.ArgumentParser()
    opts.add_argument("raw",type=Path)
    opts.add_argument("output",type=Path)
    args = opts.parse_args()
    main(args.raw,args.output)
