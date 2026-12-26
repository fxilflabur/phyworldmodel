"""Portable synthetic interface regression tests. No weights, trajectory files or GPUs needed."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
import core32 as C
import regions32 as rg
import heads32 as hd
import teacher32 as teacher
import run32
from model31 import TemporalAP
from engine32 import Mode,forecast,user_inputs
from audit32 import invariants
from score32 import connectivity


def local_mesh():
    p=np.indices((40,40)).reshape(2,-1).T
    s,d=np.triu_indices(len(p),1)
    small=np.sum((p[s]-p[d])**2,axis=1)<=2.6**2
    s,d=s[small],d[small]
    return C.Mesh("cpu",dict(x0=p,src=s,dst=d,rest=np.linalg.norm(p[s]-p[d],axis=1)))


def cpu_components(mesh,m):
    parents=list(range(1600))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    for a,b in zip(mesh.s[m].tolist(),mesh.d[m].tolist()):
        parents[root(a)]=root(b)
    counts=np.bincount([root(i) for i in range(1600)],minlength=1600)
    return int((counts>0).sum()),int(counts.max())


def bundle(a):
    torch.manual_seed(42)
    t=TemporalAP(a)
    if a=="T":
        t.delta.kernel="direct"
    return t.eval(),hd.Elastic(),hd.Hazard(),hd.EdgeRefiner()


class Check32(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        C.RECORDS=Path(__file__).resolve().parents[3]/"results/amd_v03_p32"
        cls.mesh=local_mesh()
        cls.data=teacher.one(cls.mesh,"dev",0,2)

    def test_reference(self):
        # A small local probe from the development schedule, never a holdout.
        obj=teacher.Reference(self.mesh)
        args={a:v[:2] for a,v in teacher.schedule("dev").items()}
        z=teacher.Peridynamic2DV4.simulate_batch(obj,[1130000,1130001],**args)
        d=self.data
        np.testing.assert_array_equal(z["positions"],d["x"][:,::4].numpy())
        np.testing.assert_array_equal(z["damage"],d["damage"][:,::4].numpy())
        np.testing.assert_array_equal(z["broken"],(d["first"][:,None]<=torch.arange(0,257,4)[None,:,None]).numpy())

    def test_bridges(self):
        q=invariants(self.mesh)
        self.assertTrue(q["parallel"] and q["ancestry"] and q["contact_separate"])
        self.assertEqual(q["bridge_loads"][-1],0.)

    def test_connected_components_against_union_find(self):
        g=torch.Generator().manual_seed(209)
        active=torch.rand(6,C.E,generator=g)>torch.tensor([0,.2,.7,.88,.96,1.])[:,None]
        n,m=connectivity(self.mesh,active)
        for k,a in enumerate(active):
            self.assertEqual((int(n[k]),int(m[k])),cpu_components(self.mesh,a))

    @torch.no_grad()
    def test_ledger_independence_and_causal_input(self):
        for arm in C.STEMS:
            q=run32.mechanism(self.mesh,bundle(arm),self.data,arm)
            self.assertEqual(q["shadow_gap"],0.)
            self.assertEqual(q["future_gap"],0.)
            self.assertEqual(q["same_first_step"],0.)
            self.assertGreater(q["after_break_gap"],0.)
            self.assertGreater(q["changed_k"],0.)
            self.assertGreater(q["changed_event"],0.)

    def test_prefix_has_no_future_times_or_truth_fields(self):
        for origin in (C.EARLY,C.LATE):
            v,u=user_inputs(self.data,origin)
            self.assertEqual(set(v),{"x","damage","first"})
            self.assertEqual(set(u),{"axis","A","rate","ramp"})
            self.assertTrue(((v["first"]<=origin)|(v["first"]==257)).all())
            self.assertEqual(v["x"].shape[1],origin//4+1)

    def test_censoring(self):
        first=torch.tensor([[0,77,257],[112,180,0],[257,0,257],[240,0,0]])
        t,m,e=run32.checkpoints({"first":first},76)
        self.assertEqual(e.tolist(),[77,112,257,240])
        self.assertFalse(m[0,0])
        self.assertEqual(m[2].tolist(),[False]*5+[True])
        self.assertEqual(m[3].tolist(),[True,True,True,False,False,True])
        self.assertEqual(t[1].tolist(),[111,112,128,144,176,256])

    def test_event_head_cannot_change_shadow_forces(self):
        net=bundle("D")
        p,c=user_inputs(self.data,C.LATE)
        cases=[forecast(self.mesh,net,p,c,C.LATE,a,stop=C.LATE+8,threshold=.001)
               for a in (Mode(False),Mode(False,refine=True))]
        self.assertTrue(torch.equal(cases[0]["x"],cases[1]["x"]))
        self.assertTrue(torch.equal(cases[0]["v"],cases[1]["v"]))
        self.assertGreater(int(cases[1]["active_refinements"]),0)


if __name__=="__main__":
    unittest.main(verbosity=2)
