"""Paired scene resampling and additive switch decomposition shared with the independent verifier."""
from itertools import permutations
import numpy as np

N=256
SEED=2026122832
DRAWS=10000
FACTORS=("F","N","T")
ORDERS=tuple(permutations((1,2,4)))


def weights(n=N,rng=SEED,reps=DRAWS):
    split=np.random.default_rng(rng).integers(0,n,(reps,n))
    w=np.zeros((reps,n),dtype=float)
    np.add.at(w,(np.arange(reps)[:,None],split),1)
    return w


def value(w,sample,ok):
    x=np.asarray(sample).astype(float)
    val=float(x[ok].mean())
    raw=w@(x*ok)
    den=w@ok.astype(float)
    good=den>0
    assert good.all()
    lo,hi=np.quantile(raw/den,[.025,.975])
    return dict(mean=val,lo=float(lo),hi=float(hi),n=int(ok.sum()),positive=int((x[ok]>0).sum()))


def decompose(errors):
    """errors is [switch mask, ...]. Positive entries measure error reduction."""
    assert errors.shape[0]==8
    out=np.zeros((3,*errors.shape[1:]),dtype=np.float64)
    contributions=[]
    for order in ORDERS:
        bits=0
        part=np.zeros_like(out)
        for key in order:
            part[key.bit_length()-1]=errors[bits]-errors[bits|key]
            bits|=key
        out+=part/len(ORDERS)
        contributions.append(part)
    np.testing.assert_allclose(out.sum(0),errors[0]-errors[7],atol=2.e-14,rtol=1.e-11)
    return out,np.stack(contributions)
