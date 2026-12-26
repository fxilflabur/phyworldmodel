"""Synthetic, CPU-only checks on the complete mesh. No learned weights required."""
import os
from pathlib import Path
import sys
import unittest
import torch

BASE=Path(__file__).resolve().parent
sys.path[1:1]=[str(BASE.parent/f"v3_{k}") for k in ("p33r","p33b","p33a","p32y","p32x","p32","p31","p2","p1","p0")]
for key in ("W","S","P32","S32","PR","SR"):
    os.environ.setdefault(key,str(BASE))
from test_p32 import local_mesh
from teacher32 import one
from physics4 import prepare_mesh,inputs
from transformer4 import FullTransformer,CUTS
from world4 import forecast,strict
from dev4 import audit
from features4 import packed,sample
from train4 import objective_parts


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(12)
        strict()
        cls.m=prepare_mesh(local_mesh())
        cls.d=one(cls.m,"dev",0,1)
        cls.cache=packed(cls.m,cls.d,1)
        cls.x,cls.y=sample(cls.m,cls.cache,torch.tensor([4]))
        cls.net=FullTransformer("C").eval()

    @torch.no_grad()
    def test_causal_forward(self):
        for law in ("H","C"):
            net=FullTransformer(law).eval()
            report=audit(self.m,net,self.d)
            self.assertGreater(report["ledger_disagreements"],0)
            self.assertTrue(report["blocked_future"])

    def test_score_only_velocity(self):
        from unittest.mock import patch
        import load4
        # Exercise the same shard filter and concatenation code as the GPU loader.
        def block(part,keep):
            return {k:self.d[k] for k in keep}
        with patch.object(load4,"source",side_effect=lambda g,i:i),patch.object(load4.C,"load_part",side_effect=block):
            d=load4.data("dev",0,32)
        self.assertEqual(len(d["v"]),2)
        o,plan=inputs(d,76)
        self.assertNotIn("v",o)
        self.assertNotIn("v",plan)
        self.assertEqual(o["x"].shape[1],20)

    def test_gradient_reaches_all_blocks(self):
        for law in ("H","C"):
            net=FullTransformer(law)
            loss=objective_parts(self.m,net,self.x,self.y,CUTS["full"]).sum()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            for name,module in net.named_children():
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()),0.,name)
            self.assertEqual(sum(p.numel() for p in net.parameters()),43060)
            self.assertFalse(any(isinstance(n,(torch.nn.Conv2d,torch.nn.GRU,torch.nn.LSTM)) for n in net.modules()))

    @torch.no_grad()
    def test_endpoint_symmetry(self):
        import copy
        m=self.m
        flipped=copy.copy(m)
        flipped.s,flipped.d=m.d,m.s
        a=self.net(m,self.x)
        b=self.net(flipped,self.x)
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    @torch.no_grad()
    def test_fragment_and_live_message_masks(self):
        m=self.m
        pair=int(m.inside[0,0])
        i,j=int(m.s[pair]),int(m.d[pair])
        empty=torch.zeros_like(self.x["active"])
        connected=empty.clone()
        connected[:,pair]=True
        n=torch.randn(1,m.n,32)
        altered=n.clone()
        altered[:,j]+=torch.randn(32)*10.
        edge=torch.randn(1,m.e,12)
        for allowed in (False,True):
            mask=connected if allowed else empty
            roots=m.pieces(mask)
            same=torch.equal(self.net.cells(m,n,roots)[:,i],self.net.cells(m,altered,roots)[:,i])
            self.assertEqual(same,not allowed)
            same=torch.equal(self.net.particles(m,n,edge,mask)[:,i],self.net.particles(m,altered,edge,mask)[:,i])
            self.assertEqual(same,not allowed)
        # Changing a dead edge's feature must not propagate into a live node.
        edge0=edge.clone()
        edge0[:,pair]*=300
        self.assertTrue(torch.equal(self.net.particles(m,n,edge0,empty),self.net.particles(m,n,edge,empty)))

    @torch.no_grad()
    def test_order_and_future(self):
        x=self.x
        reverse=torch.arange(14,-1,-1)
        original=self.net.encode_frame(x["history"],x["forecast"])
        history=x["history"].clone()
        history[:,:-1]=history[:,reverse]
        change=self.net.encode_frame(history,x["forecast"])
        self.assertGreater(float((change-original).abs().max()),1.e-6)
        a=CUTS["current"]
        self.assertTrue(torch.equal(self.net.encode_frame(history,x["forecast"],a),
                                    self.net.encode_frame(x["history"],x["forecast"],a)))
        view,u=inputs(self.d,76)
        polluted=dict(view,future=self.d["x"])
        with self.assertRaises(AssertionError):
            forecast(self.m,self.net,polluted,u,76,limit=.5,stop=78)
        contaminated={k:v.clone() for k,v in view.items()}
        contaminated["first"][:,5]=100
        with self.assertRaises(AssertionError):
            forecast(self.m,self.net,contaminated,u,76,limit=.5,stop=78)


if __name__=="__main__":
    unittest.main(verbosity=2)
