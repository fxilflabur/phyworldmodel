"""CPU tests for observed material evidence and forecast construction."""
import sys
from pathlib import Path
sys.path[1:1]=[str(Path(__file__).resolve().parents[1]/("v3_"+k)) for k in ("p32x","p32","p31","p2","p1","p0")]
import unittest
import torch
from belief import infer,predict_thresholds,no_softening_inputs
from sampling import representative,point_trajectory
from twins import alternative


class Cell:
    e=3

    def geometry(self,x):
        return x[...,0],None


class TestBelief(unittest.TestCase):
    def test_invert(self):
        value=torch.tensor([.043,.012,.01])
        hist=value[None,None,:,None].expand(1,20,3,2).clone()
        damage=torch.zeros(1,20,3)
        damage[:,:,0]=torch.arange(20)*4*.075*(.043-.55*.066)
        obs=dict(x=hist,first=torch.tensor([[257,257,0]]),damage=damage)
        q=infer(Cell(),obs,76)
        self.assertEqual(q.measured.tolist(),[[True,False,False]])
        self.assertAlmostEqual(q.mid[0,0].item(),.066,places=5)
        self.assertLess(q.sigma[0,0],q.sigma[0,1])
        hidden={k:obs[k] for k in ("x","first")}
        p=infer(Cell(),hidden,76)
        self.assertFalse(p.measured.any())
        self.assertEqual(no_softening_inputs(hidden)["damage"][0,-1].tolist(),[0.,0.,1.])
        obs["first"][0,1]=80
        with self.assertRaises(AssertionError):
            infer(Cell(),obs,76)

    def test_strata_and_commit(self):
        h=torch.zeros(1,20,3,2)
        b=infer(Cell(),dict(x=h,first=torch.full((1,3),257)),76)
        samples=torch.stack(list(predict_thresholds(b,16,32)))
        cell=torch.floor(16*(samples-b.lo)/(b.hi-b.lo))
        self.assertEqual(cell[:,0,0].sort().values.tolist(),list(range(16)))
        v=torch.arange(4,dtype=torch.float32)[:,None,None,None,None]
        s=dict(x=v,v=v,first=torch.tensor([90,86,257,257])[:,None,None])
        self.assertEqual(point_trajectory(s,4)["first"].item(),90)
        self.assertEqual(representative(s)["x"].item(),1.)

    def test_visible_twin(self):
        p=torch.tensor([.04,.045,.07,.02])
        alive=torch.tensor([True,True,False,True])
        seen=torch.tensor([False,True,True,False])
        prior=torch.tensor([.08,.07,.065,.05])
        a,mask=alternative(p,alive,seen,prior,torch.tensor([.075]),torch.full_like(p,.15),True)
        self.assertEqual(mask.tolist(),[True,False,False,True])
        self.assertTrue(torch.equal(a[~mask],prior[~mask]))
        self.assertTrue((a[mask]*.55>=p[mask]).all())


if __name__=="__main__":
    unittest.main(verbosity=2)
