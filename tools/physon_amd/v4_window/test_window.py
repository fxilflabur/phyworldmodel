"""The surrogate may change gradients; it cannot change an actual forward trajectory."""
import sys
import os
import unittest
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
sys.path[1:1]=[str(HERE.parent/"v4_ft")]+[str(HERE.parent/("v3_"+k)) for k in ("p33r","p33b","p33a","p32y","p32x","p32","p31","p2","p1","p0")]
for k in ("W","S","PR","SR","P32","S32","FT","FS"):
    os.environ.setdefault(k,str(HERE))

from teacher32 import one
from test_p32 import local_mesh
from window_data import prepare_mesh,strict,trace,inputs,verify_replay,FRAMES,INDEXED,FullTransformer
from window_train import parts


class Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(75)
        strict()
        cls.m=prepare_mesh(local_mesh())
        cls.d=one(cls.m,"dev",0,1)
        cls.net=FullTransformer("C").eval()

    def test_replay(self):
        r=verify_replay(self.m,self.net,self.d,128)
        self.assertTrue(r["hard_exact"] and r["ste_exact"])

    def test_estimator(self):
        records,static,_=trace(self.m,self.net,inputs(self.d,128),128)
        rec=records[0]
        x={k:rec[k] for k in INDEXED}
        x.update(static)
        t=4*FRAMES[128][0]+4
        labels=dict(goal_x=self.d["x"][:,t],goal_v=self.d["v"][:,t],raw=rec["raw"])
        gradients=[]
        values=[]
        for kind in ("HARD","STE"):
            self.net.zero_grad(set_to_none=True)
            a=parts(self.net,self.m,x,labels,kind)
            values.append(a.detach())
            a.sum().backward()
            g=torch.cat([v.grad.reshape(-1) for v in self.net.parameters()])
            self.assertTrue(torch.isfinite(g).all())
            gradients.append(g)
        self.assertTrue(torch.equal(*values))
        self.assertFalse(torch.equal(*gradients))


if __name__=="__main__":
    unittest.main(verbosity=2)
