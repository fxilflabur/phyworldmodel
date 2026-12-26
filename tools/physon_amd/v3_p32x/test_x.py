"""Synthetic tests, run on CPU."""
from pathlib import Path
import sys
sys.path[1:1]=[str(Path(__file__).resolve().parents[1]/("v3_"+k)) for k in ("p32","p31","p2","p1","p0")]
import numpy as np
import torch
import unittest
from rollx import schedules,apply_law
from datax import schedule,material
from effects import decompose,weights,value


class Check(unittest.TestCase):
    def test_table(self):
        p=torch.tensor([[0,23,88,97,257,129,257],[0,23,257,257,257,257,257]])
        t=torch.tensor([[0,23,92,257,104,129,257],[0,23,257,103,257,257,257]])
        z=schedules(p,t)
        self.assertTrue(torch.equal(z[0],p))
        self.assertTrue(torch.equal(z[7],t))
        self.assertEqual(z[1][0].tolist(),[0,23,88,257,257,129,257])
        self.assertEqual(z[2][0].tolist(),[0,23,88,97,104,129,257])
        self.assertEqual(z[4][0].tolist(),[0,23,92,97,257,129,257])
        self.assertEqual(z[8][0,4].item(),97)
        self.assertEqual(z[8][1,3].item(),256)
        bad=t.clone()
        bad[0,1]=4
        with self.assertRaises(AssertionError):
            schedules(p,bad)

    def test_exact_averaging(self):
        errors=np.array([9,7,5,4,10,6,5,1],dtype=float)[:,None]
        factors,orders=decompose(errors)
        self.assertEqual(orders.shape,(6,3,1))
        self.assertAlmostEqual(factors.sum(),8.)
        np.testing.assert_allclose(orders.sum(1),8)
        np.testing.assert_allclose(factors,orders.mean(0))
        w=weights(4,9,100)
        r=value(w,[1,2,3,4],np.ones(4,bool))
        self.assertEqual(r["mean"],2.5)
        self.assertTrue(r["lo"]<2.5<r["hi"])

    def test_irreversible_law(self):
        c=torch.tensor([.05,.05,.05,.05])
        p=torch.tensor([257,257,257,4])
        d=torch.tensor([0.,0.,.9999,1.])
        p,d=apply_law(p,d,torch.tensor([.05,.051,.04,-1.]),c,85)
        self.assertEqual(p.tolist(),[257,86,86,4])
        p2,d2=apply_law(p,d,torch.zeros(4),c,86)
        self.assertTrue(torch.equal(p2,p) and torch.equal(d2,d))

    def test_independent_material(self):
        s=schedule()
        a=material([1290000,1290001],s)
        b=material([1290001],{k:v[1:2] for k,v in s.items()})
        self.assertTrue(torch.equal(a["crit"][1],b["crit"][0]))
        self.assertFalse(torch.equal(a["k"][0],a["k"][1]))
        self.assertEqual(np.bincount(s["load_modes"]).tolist(),[64]*4)


if __name__=="__main__":
    unittest.main(verbosity=2)
