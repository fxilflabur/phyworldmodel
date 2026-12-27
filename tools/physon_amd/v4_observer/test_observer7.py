"""CPU synthetic stream checks, independent of research weights and cloud paths."""
from pathlib import Path
import sys
import unittest
import os
from dataclasses import replace
import torch

SRC=Path(__file__).resolve().parent
sys.path[1:1]=[str(SRC.parent/f"v4_{k}") for k in ("ft7c","motion","sensor","confirm","window","ft")]
for k in ("W","S","PR","SR","P32","S32","FT","FS","FW","WS","FV","VS","FA","FM","F5","K5","F6","K6"):
    os.environ.setdefault(k,str(SRC))
from test_ft import local_mesh,prepare_mesh,one,strict,FullTransformer,forecast
from observer7 import Observer,BASE,prior_view,measure
from history7 import Heads
from engine7 import World,Policy,predict
from inputs7 import compress,materials,original
from pilot7 import packets,old_equal
from audit7 import stepcheck
from learn7 import INPUT,LABEL,dataset_piece,sequence_loss


class Streaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(88)
        strict()
        cls.m=prepare_mesh(local_mesh())
        d=one(cls.m,"dev",0,1)
        params={k:v[:1] for k,v in original("dev").items()}
        cls.d=compress(d,materials(d["material_id"].tolist(),params),d["mode"],"dev",0)
        cls.prefix=prior_view(cls.d)
        cls.trunk=FullTransformer("C").eval()
        cls.net=Observer().eval()
        cls.packet=measure(cls.m,cls.d,36,True)

    @torch.no_grad()
    def test_no_measurement_is_legacy_ft_transition(self):
        y=predict(self.m,self.trunk,None,self.prefix,[],"OPEN",stop=36)
        ref=forecast(self.m,self.trunk,*self.prefix,128,limit=1.,stop=144)
        self.assertTrue(old_equal(y,ref))

    @torch.no_grad()
    def test_sensor_clock_missing_fields_and_force(self):
        r=stepcheck(self.m,self.trunk,self.net,self.d,"FT2",Policy())
        self.assertTrue(r["silent_static"])
        self.assertTrue(r["cut_force_zero"])
        self.assertGreater(r["proof_count"],0)

    @torch.no_grad()
    def test_fully_attenuated_confirmed_break(self):
        m=self.m
        w=World(m,self.trunk,self.net,*self.prefix,"M",Policy(missed=1.))
        w.advance(36)
        p=self.packet
        visible=p.known&(w.first>144)
        self.assertTrue(visible.any())
        p=replace(p,broken=p.known.clone())
        w.observe(p)
        self.assertTrue((w.cause[visible]==2).all())
        self.assertTrue((w.first[visible]==144).all())
        k,_,_,pair,live,*_=w.advance(37,True)[0]
        self.assertTrue((k>0).all())
        self.assertFalse(pair[visible].any())
        self.assertFalse(live[visible].any())
        self.assertFalse(w.output()["violations"].any())

    @torch.no_grad()
    def test_attention_history_and_excluded_sources(self):
        torch.manual_seed(7)
        raw=torch.randn(2,54,47)
        mask=torch.rand(2,54)>.35
        net=Heads().eval()
        for key,h in net.heads.items():
            memo,y,_=h(key,raw,mask)
            _,repeat,_=h(key,raw,mask,memo)
            self.assertEqual(torch.equal(y,repeat),key in ("L","G"))
            moved=raw.clone()
            moved[~mask]=13.
            z,after,_=h(key,moved,mask)
            self.assertTrue(torch.equal(memo,z))
            self.assertTrue(torch.equal(y[mask],after[mask]))
            frozen,_,_=h(key,moved,torch.zeros_like(mask),memo)
            self.assertTrue(torch.equal(frozen,memo))

    def test_separate_gradient_paths(self):
        y=predict(self.m,self.trunk,None,self.prefix,packets(self.m,self.d,True),"K",stop=48,capture=True)
        d=dataset_piece(self.m,self.d,y)
        net=Observer()
        loss=sequence_loss(self.m,net,{k:d[k] for k in INPUT},{k:d[k] for k in LABEL})
        self.assertTrue(torch.isfinite(loss).all())
        loss[2:].sum().backward(retain_graph=True)
        self.assertTrue(all(p.grad is None or p.grad.abs().sum()==0 for p in net.motion.parameters()))
        loss[:2].sum().backward()
        for _,child in net.named_children():
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in child.parameters() if p.grad is not None),0.)


if __name__=="__main__":
    unittest.main()
