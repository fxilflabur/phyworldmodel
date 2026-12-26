"""Portable checks for crossed resampling and the two independent deployment branches."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path[1:1]=[str(Path(__file__).resolve().parents[1]/("v3_"+k)) for k in ("p33b","p33a","p32y","p32x","p32","p31","p2","p1","p0")]
from crossed_r import paired,ARMS
from test_p32 import bundle,local_mesh
from teacher32 import one
from engine32 import forecast,user_inputs,Mode
from dynamicsb import run
from advance import hybrid
from spatial import Spatial,attach
from run32 import configure


class Replicate(unittest.TestCase):
    def test_orientations(self):
        import crossed_r as study
        n=study.DRAWS
        study.DRAWS=1000
        try:
            # Case and seed contributions affect distinct comparisons.
            v={k:np.ones((256,16,4,2)) for k in ARMS}
            v["risk19"]-=np.linspace(.01,.16,16)[None,:,None,None]
            v["hybrid32"]-=np.linspace(.1,.2,256)[:,None,None,None]
            masks={19:np.ones((256,4),bool),32:np.ones((256,4),bool)}
            masks[32][:128,2]=False
            out=paired(v,masks)
            dose=next(z for z in out if z["left"]=="risk19" and z["primary"])
            belief=next(z for z in out if z["left"]=="hybrid32" and z["primary"])
            cut=next(z for z in out if z["left"]=="hybrid32" and z["h"]=="after16")
            self.assertAlmostEqual(dose["cases_lo"],dose["cases_hi"],places=9)
            self.assertGreater(dose["both_hi"]-dose["both_lo"],.01)
            self.assertAlmostEqual(belief["seeds_lo"],belief["seeds_hi"],places=9)
            self.assertGreater(belief["both_hi"]-belief["both_lo"],.001)
            self.assertEqual(cut["n"],128)
            self.assertLess(cut["delta"],belief["delta"])
        finally:
            study.DRAWS=n

    @torch.no_grad()
    def test_early_late(self):
        torch.set_num_threads(2)
        configure()
        m=attach(local_mesh())
        models=(*bundle("D")[:3],Spatial("A3"))
        d=one(m,"dev",0,2)
        p=dict(scale=2.,threshold=.4)
        beta=[-.12,.12,-.25,-.25]
        for at in (76,128):
            v=user_inputs(d,at)
            y=forecast(m,models,*v,at,Mode(True),stop=at+8,beta=beta,**p)
            z=(run(m,models,v,p,beta,"A0",stop=at+8) if at==76 else
               hybrid(m,models,*v,at,p,beta,use_estimate=False,stop=at+8))
            self.assertTrue(all(torch.equal(y[k],z[k]) for k in ("x","v","first")))


if __name__=="__main__":
    unittest.main(verbosity=2)
