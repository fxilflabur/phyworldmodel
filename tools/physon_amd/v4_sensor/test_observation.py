"""CPU-only finite, causal and measurement availability checks on the production mesh."""
from pathlib import Path
import unittest
import os
import sys
import torch

BASE=Path(__file__).resolve().parent
sys.path[1:1]=[str(BASE.parent/f"v4_{k}") for k in ("confirm","window","ft")]
for k in ("W","S","P32","S32","PR","SR","FT","FS","FW","WS","FV","VS"):
    os.environ.setdefault(k,str(BASE))
from test_ft import local_mesh,one,prepare_mesh,inputs,FullTransformer,strict,forecast,packed,sample
from sensor import observed_prefix,mark,replace_features,SensorTransformer
from physics4 import material_sequence,static_inputs,plan


class Observation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(137)
        strict()
        cls.m=prepare_mesh(local_mesh())
        cls.d=one(cls.m,"dev",0,1)
        cls.net=FullTransformer("C").eval()
        cls.view=inputs(cls.d,128)

    def test_damage_cannot_leak(self):
        obs,act=self.view
        for mode,n in (("gap",20),("none",0)):
            fake=obs["damage"].clone()
            fake[:,n:]=torch.nan
            normal=observed_prefix(self.view,mode)
            changed=observed_prefix((dict(obs,damage=fake),act),mode)
            self.assertTrue(torch.equal(normal[0]["damage"],changed[0]["damage"]))
            for j in range(33):
                missing=normal[0]["damage"][:,j]
                if j<n:
                    self.assertTrue(torch.equal(missing,obs["damage"][:,j]))
                else:
                    alive=obs["first"]>4*j
                    self.assertTrue((missing[~alive]==1).all())
                    fill=obs["damage"][:,19] if n else torch.zeros_like(missing)
                    self.assertTrue(torch.equal(missing[alive],fill[alive]))
            for net in (self.net,SensorTransformer().eval()):
                if isinstance(net,SensorTransformer):
                    net.observation=mode
                a=forecast(self.m,net,*normal,128,limit=1.,stop=136)
                b=forecast(self.m,net,*changed,128,limit=1.,stop=136)
                self.assertTrue(all(torch.equal(a[key],b[key]) for key in ("x","v","first","cum","residual","violations")))

    def test_train_and_deploy_agree_on_live_bonds(self):
        m=self.m
        cached=packed(m,self.d,1)
        cached["origin"][:,4:]=32
        data,_=sample(m,cached,torch.tensor([4]))
        for mode in ("gap","none"):
            prefix,drive=observed_prefix(self.view,mode)
            live=prefix["first"]>128
            flag=torch.arange(8)[None]>=(1 if mode=="gap" else 0)
            for marked in (False,True):
                mat=material_sequence(m,prefix,128)
                initial=static_inputs(m,plan(m,drive),prefix,128)[0]
                if marked:
                    mat,initial=mark(mat,initial,flag)
                    self.assertTrue((mat[:,:,flag[0],4]==-1).all() and (initial[:,:,5]==-1).all())
                x,y=replace_features(data["material"],data["initial"],cached["initial"][:,0].float(),
                                     torch.tensor([mode=="gap"]),marked)
                self.assertTrue(torch.equal(x.half()[live],mat.half()[live]))
                self.assertTrue(torch.equal(y.half()[live],initial.half()[live]))

    def test_full_is_unchanged(self):
        self.assertIs(observed_prefix(self.view,"full"),self.view)
        with self.assertRaises(AssertionError):
            observed_prefix(inputs(self.d,76),"none")
        with self.assertRaises(AssertionError):
            observed_prefix(self.view,"unauthorized")


if __name__=="__main__":
    unittest.main()
