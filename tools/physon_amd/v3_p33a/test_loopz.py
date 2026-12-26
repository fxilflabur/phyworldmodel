"""CPU tests on synthetic graphs for the paired deployment path."""
from pathlib import Path
import sys
sys.path[1:1]=[str(Path(__file__).resolve().parents[1]/("v3_"+k)) for k in ("p32x","p32","p31","p2","p1","p0")]
import unittest
import torch
from test_p32 import local_mesh,bundle
from engine32 import forecast,Mode,user_inputs
from teacher32 import one
from run32 import configure
from spatial import Spatial,attach,TYPES
from loopz import simulate
from fastz import FlatSpatial
from featuresz import align
from regions32 import program


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(72)
        torch.set_num_threads(2)
        configure()
        cls.m=attach(local_mesh())
        cls.d=one(cls.m,"dev",0,2)
        cls.view=user_inputs(cls.d,76)
        cls.policy=dict(scale=2.,threshold=.55)
        cls.beta=[-.1,.15,-.2,.02]

    def test_origins(self):
        d=self.d
        c=program(self.m,d)
        for at in (19,32):
            f=at+1
            obs=align(self.m,d,c,f,at)
            expected=torch.where(d["first"]>4*f,d["damage"][:,4*at].float(),1.)
            self.assertTrue(torch.equal(expected,obs["damage"]))
            self.assertTrue(torch.equal(obs["dd"][obs["alive"]],torch.zeros_like(obs["dd"][obs["alive"]])))

    def test_paired(self):
        for a in ("R","D"):
            model=bundle(a)
            for kind in ("record","A0","A1"):
                mode=Mode(kind!="record",refine=kind=="A1")
                ref=forecast(self.m,model,*self.view,76,mode,**self.policy,beta=self.beta,stop=84)
                got=simulate(self.m,model,*self.view,76,self.policy,self.beta,kind=kind,stop=84)
                for key in ("x","v","first","cum"):
                    self.assertTrue(torch.equal(ref[key],got[key]),key)

    def test_gather_and_quota(self):
        for name in TYPES:
            base=bundle("D")
            ref=Spatial(name)
            clone=FlatSpatial(name)
            clone.load_state_dict(ref.state_dict())
            for path in ([name,"A2full","A2random","A2strain"] if name=="A2" else [name]):
                z=[simulate(self.m,(*base[:3],h),*self.view,76,self.policy,self.beta,kind=path,stop=78)
                   for h in (ref,clone)]
                for key in ("x","v","first","cum","reads"):
                    self.assertTrue(torch.equal(z[0][key],z[1][key]),(path,key))
                count=z[0]["reads"].item()
                self.assertEqual(count,z[0]["eligible"].item() if path=="A2full" else 2*2*3026)


if __name__=="__main__":
    unittest.main(verbosity=2)
