"""Post-hoc diagnostic only: crossed bootstrap and error by event density.
Uses sealed sufficient statistics. No additional forecasts or changes to selection.
"""
from pathlib import Path
import csv
import json
import numpy as np
from gate32 import R,S,read,check_seal,digest

SEED=2026122733
N=256
DRAWS=50000
TIMES=["before","at","after4","after8","after16","end"]
ARMS=("R","D","T")


def dump(name,rows):
    with (R/"secondary"/(name+".csv")).open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    check_seal()
    assert read(R/"tables/summary.json")["completed"]
    out=R/"secondary"
    out.mkdir()
    data=[]
    risks=[]
    for arm in ARMS:
        seeds=[]
        for s in range(42,47):
            f=S/f"stats/score{arm}_{s}.npz"
            assert digest(f)==read(R/f"score/score{arm}_{s}.json")["result"]["stats_sha"]
            with np.load(f) as z:
                valid=z["valid_76"][:N]
                off=z["record"][:N]
                on=z["write"][:N]
                seeds.append((on-off)[:,:,0])
                risks.append((arm,s,off[:,-1],on[:,-1]))
        data.append(np.stack(seeds))
    # Counts use exactly the same sampled families and seeds for all arms and horizons.
    x=np.stack(data).transpose(2,0,1,3)
    x=x*valid[:,None,None,:]
    rng=np.random.default_rng(SEED)
    chunks=[]
    for _ in range(DRAWS//500):
        ix=rng.integers(0,N,(500,N))
        js=rng.integers(0,5,(500,5))
        w=np.zeros((500,N))
        np.add.at(w,(np.arange(500)[:,None],ix),1.)
        sums=(w@x.reshape(N,-1)).reshape(500,3,5,6)
        means=sums/(w@valid)[:,None,None,:]
        chunks.append(np.take_along_axis(means,js[:,None,:,None],axis=2).mean(2))
    y=np.concatenate(chunks)
    result=[]
    for i,a in enumerate(ARMS):
        for j,t in enumerate(TIMES):
            lo,hi=np.quantile(y[:,i,j],[.025,.975])
            result.append(dict(arm=a,h=t,mean=float(data[i][:,valid[:,j],j].mean()),lo=float(lo),hi=float(hi)))
    dump("seed_family",result)
    # Density bands use only truth at the endpoint and do not drive inference.
    bands=[]
    m=risks[0][2][:,12]
    cuts=np.quantile(m,[.25,.5,.75])
    index=np.digitize(m,cuts)
    for i,a in enumerate(ARMS):
        for j in range(4):
            off=np.stack([x[2] for x in risks if x[0]==a])[:,index==j]
            on=np.stack([x[3] for x in risks if x[0]==a])[:,index==j]
            assert np.array_equal(off[:,:,12],on[:,:,12])
            delta=on[:,:,0]-off[:,:,0]
            bands.append(dict(arm=a,quartile=j+1,n=on.shape[1],actual=on[:,:,12].mean(),
                          proposed_record=off[:,:,11].mean(),proposed_write=on[:,:,11].mean(),
                          record=off[:,:,0].mean(),write=on[:,:,0].mean(),delta=delta.mean(),
                          improved=(delta.mean(0)<0).sum()))
    dump("density",bands)
    (out/"method.json").write_text(json.dumps(dict(post_hoc=True,bootstrap=DRAWS,seed=SEED,
                gate_changed=False,thresholds=cuts.tolist(),source=digest(Path(__file__))),indent=2)+"\n")



if __name__=="__main__":
    main()
