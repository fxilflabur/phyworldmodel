"""Test material reductions without depending on any simulator, labels or checkpoints."""
import argparse
import itertools
import math
import json
import numpy as np


def reference(x):
    q=x.astype(np.float64)
    e=np.frexp(abs(q).max(-1,keepdims=True))[1]
    scale=np.ldexp(np.ones_like(e,dtype=np.float64),47-e)
    high=np.rint(q*scale)
    low=np.rint((q*scale-high)*(1<<47))
    return ((high.sum(-1)+low.sum(-1)/(1<<47))/scale[...,0]).astype(np.float32)


def run(use_torch=False):
    if use_torch:
        from sums24 import stable_sum
        import torch
        torch.set_num_threads(2)
        def evaluate(x):
            t=stable_sum(torch.from_numpy(x.copy()),-1).numpy()
            assert np.array_equal(t,reference(x))
            return t
    else:
        evaluate=reference
    x=np.array(list(itertools.permutations([1.,2.**-24,2.**-53,2.**-53])),np.float32)
    # Left fold is explicit so the original counterexample is independent of BLAS and reduction trees.
    old=x[:,0].astype(float)
    for t in x.T[1:]:
        old+=t
    before=np.unique(old.astype(np.float32),return_counts=True)
    assert len(before[0])==2 and sorted(before[1])==[8,16]
    correct=np.float32(math.fsum(x[0]))
    assert np.all(evaluate(x)==correct)
    rng=np.random.default_rng(2410026)
    count,disagree=0,0
    for k in range(1,33):
        vals=np.ldexp(rng.uniform(-1.,1.,(512,k)),rng.integers(-120,32,(512,k))).astype(np.float32)
        vals[0,:]=0.
        vals[1,:]=np.nextafter(np.float32(0.),np.float32(1.))
        expected=np.array([math.fsum(row) for row in vals],np.float32)
        orig=evaluate(vals)
        disagree+=int((expected!=orig).sum())
        for _ in range(4):
            changed=evaluate(np.take_along_axis(vals,rng.random(vals.shape).argsort(1),1))
            assert np.array_equal(orig,changed)
            count+=len(vals)
    result=dict(order_checks=count,different_from_fsum=disagree,sums=32*512,
                four_operand_frequencies=before[1].tolist(),stable_unique=1,stable_four=float(correct))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--torch",action="store_true")
    print(json.dumps(run(p.parse_args().torch),sort_keys=True))
