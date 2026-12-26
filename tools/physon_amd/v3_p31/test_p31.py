"""Synthetic CPU checks. No frozen test panel, SSH, GPU or training required."""
from pathlib import Path
import os
import sys
import unittest

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(HERE.parent/"v3_p0"))
import model31 as M
import checks31
import eval31
from fork31 import ForkedPD
from pd_reference_v4 import Peridynamic2DV4


def sample(n):
    torch.manual_seed(194)
    z=dict(res=torch.randn(n,65,100,2)*.0004,axis=torch.randn(n,100,2)*4,
           feat=torch.randn(n,65,100,32)*.5,external=torch.randn(n,65,10)*.1)
    return M.data_from(z,device="cpu")


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(350)
        torch.set_num_threads(2)

    def test_bond_invariants(self):
        self.assertLess(checks31.mechanics()["servo_error"],1.e-12)

    def test_fork_does_not_modify_nominal_solver(self):
        old=Peridynamic2DV4(side=5,device="cpu").simulate_batch([3001,3002])
        new=ForkedPD(side=5,device="cpu").simulate_batch([3001,3002])
        for k in old:
            np.testing.assert_array_equal(old[k],new[k])
        np.testing.assert_array_equal(old["positions"][:,24],new["hold"][:,0])
        self.assertGreater(np.max(np.abs(old["positions"][:,40]-new["hold"][:,-1])),.001)

    def test_causality(self):
        data=sample(2)
        idx=torch.arange(2)
        t=torch.tensor([19,48])
        changed={k:x.clone() for k,x in data.items()}
        for name in ("res","feat"):
            for i in idx:
                changed[name][i,t[i]+1:]=torch.nan
        for arm in (*M.ARMS,"Tnow"):
            a=M.features(data,idx,t,arm)
            b=M.features(changed,idx,t,arm)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
            self.assertEqual(len(a[2][0]),16)
        x,_,_=M.features(data,idx,t,"T")
        z,_,_=M.features(data,idx,t,"T","shuffle",eval31.prefix_shuffle(2,"cpu"))
        self.assertTrue(torch.equal(x[:,-1],z[:,-1]))
        self.assertTrue(torch.equal(x[...,38:],z[...,38:]))
        self.assertFalse(torch.equal(x[:,:-1,:,:38],z[:,:-1,:,:38]))
        self.assertTrue(torch.equal(x[0,0,:,:32],data["feat"][0,4]))

    def test_attention_output_and_backward(self):
        m=M.LastAttention()
        x=torch.randn(16,101,96,requires_grad=True)
        for kernel in ("sdpa","batched","direct"):
            m.kernel=kernel
            actual=m.last(x[-1],m.project(x))
            y=m.full(x)
            a=torch.autograd.grad(actual.square().mean(),[x,*m.parameters()])
            b=torch.autograd.grad(y.square().mean(),[x,*m.parameters()])
            self.assertLess(float((actual-y).abs().max().detach()),1.e-5)
            self.assertLess(max(float((u-v).abs().max()) for u,v in zip(a,b)),1.e-6)

    def test_shared_inputs_and_gradient(self):
        data=sample(3)
        for arm in (*M.ARMS,"Tnow"):
            m=M.TemporalAP(arm)
            if arm.startswith("T"):
                m.delta.kernel="direct"
            loss=M.objective(data)(m,torch.tensor([0,44,89]))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            if arm!="AP":
                self.assertGreater(sum(float(x.grad.norm()) for x in m.delta.parameters()),0.)

    def test_controls_and_reference(self):
        data=sample(1)
        alt={k:v.clone() for k,v in data.items()}
        alt["external"][:,25:,0]*=.5
        for arm in ["AP","F","R","D","G","T","Tnow"]:
            ref=M.TemporalAP(arm)
            if arm.startswith("T"):
                ref.delta.kernel="direct"
            rows,ck=eval31.score_raw(ref,data,alt,cpu=True)
            self.assertEqual(rows["normal"].shape,(1,5,16,3))
            self.assertTrue(np.isfinite(rows["normal"]).all())
            self.assertLess(ck["integration_max"],1e-6)
            self.assertGreater(rows["control_effect"][0,-1,1],0.)
            if arm in ("D","G","T"):
                self.assertGreater(rows["output_shift"].max(),0.)


if __name__=="__main__":
    unittest.main(verbosity=2)
