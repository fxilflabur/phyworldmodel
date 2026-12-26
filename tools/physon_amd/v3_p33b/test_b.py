"""Fork ownership, deployment equivalence and quota tests on a synthetic CPU graph."""
from pathlib import Path
import sys
sys.path[1:1]=[str(Path(__file__).resolve().parents[1]/("v3_"+k)) for k in ("p33a","p32y","p32x","p32","p31","p2","p1","p0")]
import torch
import unittest
from test_p32 import local_mesh,bundle
from spatial import attach,Spatial
from loopz import simulate
from dynamicsb import World,Benefit,AT,run,targets,scale_scores
from engine32 import user_inputs
from teacher32 import one
from run32 import configure


class Branch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()
        torch.set_num_threads(3)
        cls.m=attach(local_mesh())
        cls.nets=(*bundle("D")[:3],Spatial("A3"))
        cls.d=one(cls.m,"dev",0,2)
        cls.view=user_inputs(cls.d,76)
        cls.policy=dict(scale=2.,threshold=.4)
        cls.beta=[.11,-.2,.05,.05]

    @torch.no_grad()
    def test_shared_prefix(self):
        a=World(self.m,self.nets,*self.view,self.policy,self.beta)
        a.advance(4,"A0")
        other=a.fork()
        initial=other.evidence().clone()
        frame=other.hist.buffer[-1][0]
        a.advance(4,"risk64")
        self.assertEqual(other.k,80)
        self.assertTrue(torch.equal(other.evidence(),initial))
        self.assertEqual(other.hist.buffer[-1][0],frame)
        self.assertEqual(int(other.reads),0)
        other.advance(4,"A0")
        original=simulate(self.m,self.nets,*self.view,76,self.policy,self.beta,kind="A0",stop=84)
        self.assertTrue(torch.equal(other.x,original["x"][:,-1]))

    @torch.no_grad()
    def test_equivalence(self):
        args=(self.m,self.nets)
        for src,kind in (("record","record"),("A0","A0"),("A3","risk3026")):
            y=simulate(*args,*self.view,76,self.policy,self.beta,kind=src,stop=84)
            z=run(*args,self.view,self.policy,self.beta,kind,stop=84)
            self.assertTrue(all(torch.equal(z[k],y[k]) for k in ("x","v","first","cum")))

    @torch.no_grad()
    def test_bounded_scores(self):
        t=torch.randn(2,100)
        self.assertTrue(torch.allclose(scale_scores(t)*scale_scores(t,True),torch.ones_like(t)))
        init=World(self.m,self.nets,*self.view,self.policy,self.beta)
        router=Benefit(init.evidence().shape[-1])
        y=run(self.m,self.nets,self.view,self.policy,self.beta,"gain256",router,stop=96)
        self.assertEqual(int(y["reads"]),256*2*20)
        self.assertEqual(int(y["routes"]),2)
        p=self.d["x"][:,92:253:16]
        yy=torch.stack((p,p+.01),dim=2)
        self.assertTrue((targets(self.m,yy,self.d["x"])<0).all())


if __name__=="__main__":
    unittest.main(verbosity=2)
