"""Post hoc assignment control. Keep candidate shares, sibling pairs and seed correlations."""
import numpy as np

TRIALS=50000


def association(d,seed):
    choice=d["choice"].astype(np.int64)
    seeds,n,twins=choice.shape
    assert (seeds,n,twins)==(8,128,2)
    indicators=np.eye(4)[choice].transpose(1,2,0,3)
    names=("position","dynamic","leakage","support","tp","truth","pred")
    observations=np.stack([d[k] for k in names],-1).transpose(1,2,0,3,4)
    # Matrix of results when family f receives all the choices made for family g.
    # A common random sibling reversal within g preserves cross-seed dependencies.
    tables=[]
    for policy in (indicators,indicators[:,::-1]):
        tables.append(np.einsum("ftskm,gtsk->fgtm",observations,policy,optimize=True)/seeds)
    table=np.stack(tables,2)
    def summary(matches):
        x=matches.mean((1,2))
        u=matches[...,3].reshape(len(matches),n*twins)
        k=int(np.ceil(.1*n*twins))
        tail=np.partition(u,-k,axis=-1)[:,-k:].mean(1)
        return np.column_stack([x[:,:4],tail,2*x[:,4]/(x[:,5]+x[:,6])])
    f=np.arange(n)
    actual=summary(table[f,f,0][None])[0]
    expected=table.mean(axis=(0,1,2,3))
    rng=np.random.default_rng(seed)
    windows=[]
    for j in range(0,TRIALS,250):
        permutation=rng.random((250,n)).argsort(1)
        swap=rng.integers(0,2,size=(250,n))
        windows.append(summary(table[f,permutation,swap]))
    null=np.concatenate(windows)
    report={}
    for j,name in enumerate((*names[:4],"tail","f1")):
        values=null[:,j]
        reference=float(expected[j]) if j<4 else float(values.mean())
        better=values>=actual[j] if name=="f1" else values<=actual[j]
        report[name]=dict(actual=float(actual[j]),null_mean=reference,
             null_interval=np.quantile(values,[.0125,.9875]).tolist(),
             improvement=float(actual[j]-reference if name=="f1" else 1.-actual[j]/reference),
             fraction_at_least_as_good=float((1+better.sum())/(1+TRIALS)))
    return report
