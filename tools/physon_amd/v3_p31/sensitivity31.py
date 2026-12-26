"""Post-hoc robustness diagnostic; cannot modify the registered choice or promotion tests."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

R=Path(__file__).resolve().parents[3]/"results/amd_v03_p31"
ROUNDS=50000
SEED=2026122622


def compute():
    values={}
    with (R/"tables/family_errors.csv").open(encoding="utf8",newline="") as f:
        for z in csv.DictReader(f):
            a=values.setdefault(z["arm"],np.full((5,256),np.nan))
            a[int(z["seed"])-42,int(z["family"])]=float(z["pos16"])
    assert all(np.isfinite(v).all() for v in values.values())
    # One shared draw of families and (in the crossed variant) seeds, never independent arms.
    rng=np.random.default_rng(SEED)
    pairs=[("T","D"),("T","Tnow"),("D","R"),("T","G"),("R","F")]
    delta=np.stack([values[a]-values[b] for a,b in pairs])
    outputs=[]
    for lo in range(0,ROUNDS,500):
        i=rng.integers(0,256,(500,256))
        j=rng.integers(0,5,(500,5))
        w=np.zeros((500,256))
        np.add.at(w,(np.arange(500)[:,None],i),1.)
        subs=(w@delta.reshape(-1,256).T/256).reshape(500,len(pairs),5)
        outputs.append(np.stack([subs.mean(-1),np.take_along_axis(subs,j[:,None,:],-1).mean(-1)],axis=-1))
    dist=np.concatenate(outputs)
    out={}
    for k,(a,b) in enumerate(pairs):
        gap=delta[k]
        out[a+"-"+b]=dict(mean=float(gap.mean()),seed_differences=gap.mean(1).tolist(),
                          family_only=np.quantile(dist[:,k,0],[.025,.975]).tolist(),
                          family_and_seed=np.quantile(dist[:,k,1],[.025,.975]).tolist())
    return dict(registered_gate_changed=False,post_hoc=True,resamples=ROUNDS,seed=SEED,horizon=16,position_differences=out)


if __name__=="__main__":
    dst=R/"robustness.json"
    text=json.dumps(compute(),indent=2,sort_keys=True,allow_nan=False)+"\n"
    if "--check" in sys.argv:
        prior=json.loads(dst.read_text(encoding="utf8"))
        for name,cur in json.loads(text)["position_differences"].items():
            for key,val in cur.items():
                np.testing.assert_allclose(val,prior["position_differences"][name][key],rtol=0,atol=1e-14)
        print("Sensitivity diagnostics match the published values")
    else:
        with dst.open("x",encoding="utf8",newline="\n") as f:
            f.write(text)
        print(text)
