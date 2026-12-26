"""Portable synthetic tests. No cloud model or test trajectories required."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
os.environ.setdefault("PRIMARY",str(SRC))
os.environ.setdefault("E",str(SRC))
import coarse
import fine
import motion
import policy
from common import ALPHA,BETA,k_counts
from models_p1_fine import P1DualQKV
from build_p1_datasets import local_topology
sys.path.insert(0,str(SRC/"extension"))
from independent import f1_oracle,f1_value


class Invariants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_projection_and_no_lookahead(self):
        n=4
        d={"res":torch.randn(n,65,100,2)*.001,"feat":torch.randn(n,65,100,32),
           "external":torch.randn(n,65,10),"axis":torch.randn(n,100,2),"offsets":torch.arange(1,17)}
        i=torch.arange(n)
        t=torch.tensor([6,18,24,48])
        orig=coarse.inputs_at(d,i,t)
        for j in range(n):
            for key in ("res","feat"):
                d[key][j,t[j]+1:]=float("nan")
        mutated=coarse.inputs_at(d,i,t)
        for a,b in zip(orig,mutated):
            self.assertTrue(torch.equal(a,b))
        pred,_,_=coarse.GridDynamics()(*mutated,16,True)
        r,v,_=orig[1].chunk(3,-1)
        for k in range(16):
            nxt,u=pred[:,k].chunk(2,-1)
            self.assertLess(float((u-ALPHA*v-BETA*r).detach().mean(1).abs().max()),1e-8)
            self.assertTrue(torch.allclose(nxt,r+u))
            r,v=nxt,u

    def test_p1_parity_and_zero_adapter(self):
        u,v,*_=local_topology()
        m=P1DualQKV(u,v)
        x=torch.randn(2,144,8)
        e=torch.randn(2,len(u),20)
        y=m(x,e)
        for conditioned in (False,True):
            f=fine.Fine(u,v,conditioned)
            missing,unexpected=f.load_state_dict(m.state_dict(),strict=False)
            self.assertFalse(unexpected)
            self.assertTrue(all(k.startswith("adapter.") for k in missing))
            z=f(x,e,torch.randn(2,96))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(y,z)))

    def test_hard_and_soft_budgets(self):
        for k,n in ((0,0),(.1,4435),(.2,8870),(1/3,14784),(.5,22176),(.75,33264),(1.,44352)):
            counts=k_counts(1232,k)
            self.assertEqual(int(counts.sum()),n)
            result=policy.select(torch.ones(1232,36),torch.tensor(counts))
            self.assertTrue(np.array_equal(result.sum(1).numpy(),counts))
        x=torch.randn(24,36,requires_grad=True)
        k=torch.randint(4,29,(24,1))
        soft=policy.soft_gate(x,k)
        self.assertLess(float((soft.sum(1,keepdim=True)-k).detach().abs().max()),.03)
        (soft*torch.randn_like(x)).mean().backward()
        self.assertTrue(x.grad.isfinite().all() and x.grad.abs().max()>0)
        self.assertLess(float(x.grad.sum(1).abs().max()),1e-6)

    def test_f1_oracle_with_brute_force(self):
        for _ in range(16):
            low=torch.randint(0,60,(2,36,5)).double()
            high=torch.randint(0,60,(2,36,5)).double()
            low[:,:,2]=60-low[:,:,0]
            high[:,:,2]=60-high[:,:,0]
            mask,_=f1_oracle(low,high,torch.ones(2,dtype=torch.long))
            actual=f1_value((low+(high-low)*mask[...,None]).sum((0,1)))
            diff=high-low
            brute=f1_value(low.sum((0,1))+diff[0,:,None,:]+diff[1,None,:,:]).max()
            self.assertLess(float((actual-brute).abs()),1e-12)

    def test_center_restriction(self):
        x=torch.randn(7,16,8)
        h=torch.randn(7,96)
        d=torch.randn(7,4,2)*.02
        pred=motion.Motion()(x,h,d,"soft")
        post=pred+(d-pred.mean(2))[:,:,None,:]
        self.assertLess(float((post.mean(2)-d).detach().abs().max()),1e-6)

    def test_training_calibration(self):
        rng=np.random.default_rng(482)
        logits=rng.normal(size=8192)
        y=rng.binomial(1,1/(1+np.exp(-2*logits+1)))
        fitted=fine.calibrate(y,logits)
        self.assertTrue(1.7<fitted["scale"]<2.3 and -1.2<fitted["bias"]<-.8)
        self.assertLess(fitted["nll"],fine.stats(y,logits)["nll"])


if __name__=="__main__":
    unittest.main(verbosity=2)
