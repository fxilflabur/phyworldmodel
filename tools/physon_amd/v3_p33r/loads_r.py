"""Post-hoc heterogeneity check. Per-loading paired intervals; no additional tuning."""
from pathlib import Path
import csv
import sys
import numpy as np

TAB=Path(__file__).resolve().parents[3]/"results/amd_v03_p33r/tables"
NAMES=("X","Y","biaxial","oblique")
KEYS=(("A019","record19"),("risk19","A019"),("hybrid32","A032"))
SEED=2026123434
N=50000


def read(name):
    with (TAB/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def main(check=False):
    data=read("errors_end")
    reported=read("strata")
    assert len(data)==256*16
    mode=np.array([int(z["mode"]) for z in data]).reshape(256,16)
    assert (mode==mode[:,:1]).all()
    grid={}
    for path in {k for v in KEYS for k in v}:
        grid[path]=np.array([[float(z[path+"_"+key]) for key in ("pos","vel")] for z in data]).reshape(256,16,2)
    rng=np.random.default_rng(SEED)
    result=[]
    for i,group in enumerate(NAMES):
        good=mode[:,0]==i
        assert int(good.sum())==64
        diffs=np.stack([grid[p][good]-grid[q][good] for p,q in KEYS],2)
        blocks=[]
        for _ in range(N//500):
            samples=rng.integers(0,64,(500,64))
            seeds=rng.integers(0,16,(500,16))
            w=np.bincount((samples+np.arange(500)[:,None]*64).ravel(),minlength=500*64).reshape(500,64).astype(float)
            x=(w@diffs.reshape(64,-1)).reshape(500,16,3,2)/64.
            blocks.append(x[np.arange(500)[:,None],seeds].mean(1))
        bands=np.quantile(np.concatenate(blocks),[.025,.975],axis=0)
        for j,(p,q) in enumerate(KEYS):
            for col,metric in enumerate(("pos","vel")):
                u=grid[p][good,:,col]
                v=grid[q][good,:,col]
                expected=lambda k:float(next(t[metric] for t in reported if t["h"]=="end" and t["loading"]==group and t["path"]==k))
                np.testing.assert_allclose([u.mean(),v.mean()],[expected(p),expected(q)],atol=1.e-12)
                result.append(dict(loading=group,left=p,right=q,metric=metric,n=64,mean=u.mean()-v.mean(),
                                   relative=u.mean()/v.mean()-1.,lo=bands[0,j,col],hi=bands[1,j,col],
                                   seeds_better=int((u.mean(0)<v.mean(0)).sum()),families_better=int((u.mean(1)<v.mean(1)).sum())))
    if check:
        prior=read("loads_posthoc")
        assert len(prior)==len(result)
        for old,new in zip(prior,result):
            for k,v in new.items():
                if isinstance(v,str):
                    assert old[k]==v
                else:
                    np.testing.assert_allclose(float(old[k]),v,atol=1.e-12)
    else:
        with (TAB/"loads_posthoc.csv").open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(result)
    print("PASS",len(result),"exploratory loading contrasts")


if __name__=="__main__":
    main("--check" in sys.argv)
