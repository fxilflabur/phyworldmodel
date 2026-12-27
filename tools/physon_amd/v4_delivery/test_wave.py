"""Small disconnected CPU regressions. No checkpoints, evaluation files or external services."""
import os
import sys
from pathlib import Path
from dataclasses import replace
import unittest
import torch
import numpy as np

SRC=Path(__file__).resolve().parent
sys.path[1:1]=[str(SRC.parent/f"v4_{k}") for k in ("revision","wave","ft7d","ft7c","ft7b","observer",
                                                   "motion","sensor","confirm","window","ft")]
for name in "W S FT FS F5 K5 F6 K6 F7 K7 F7B K7B F7C K7C FA FM P32 S32 PR SR FW WS FV VS F7D K7D A89 WX SXW".split():
    os.environ.setdefault(name,str(SRC))
from test_ft import local_mesh,prepare_mesh,one,FullTransformer
from observer7 import Observer,prior_view,measure
from inputs7 import compress,materials,original
from engine7 import Policy
from revision8 import RevisedWorld
from camera9 import CameraFrame,patches,visible_from_pixels
from raster9 import captured
from tracker9 import VisualTracker,VideoInput
from bodies10 import Mesh3,cases,model_inputs
from dynamics10 import evolve
from material10 import VolumeTransformer
from check10 import replay


class ControlledObserver(Observer):
    probability=.9

    def material(self,*args):
        h,y,logits=super().material(*args)
        y[...,4]=self.probability
        return h,y,logits


class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(88)
        cls.m=prepare_mesh(local_mesh())
        d=one(cls.m,"dev",0,1)
        params={k:v[:1] for k,v in original("dev").items()}
        cls.d=compress(d,materials(d["material_id"].tolist(),params),d["mode"],"dev",0)
        cls.prefix=prior_view(cls.d)
        cls.trunk=FullTransformer("C").eval()

    @torch.no_grad()
    def test_evidence_and_irrevocability(self):
        obs=ControlledObserver().eval()
        entry=(obs,"RISK",Policy(missed=.7))
        state=RevisedWorld(self.m,self.trunk,entry,self.prefix,(1.,.24))
        state.advance(36)
        p=measure(self.m,self.d,36,True)
        p=replace(p,broken=p.known.clone())
        state.observe(p)
        held=state.pending.clone()
        committed=state.first<=144
        self.assertTrue(held.any() and committed.any() and (state.cause==2).any())
        with self.assertRaises(ValueError):
            state.observe(p)
        with self.assertRaises(ValueError):
            state.advance(36)
        for frame,q in [(40,.25),(44,.05)]:
            obs.probability=q
            pair=state.advance(frame,True)[0][3]
            self.assertFalse(pair[committed].any())
            prior=state.pending.clone()
            a=state.evidence.clone()
            state.observe(measure(self.m,self.d,frame,False))
            touched=(state.evidence>a)&prior&(state.first>256)
            self.assertTrue(touched.any())
            self.assertTrue((state.first[committed]<=144).all())
            self.assertTrue((state.pending[touched]==(q>=.15)).all())
            self.assertTrue(torch.equal(touched if q<.15 else torch.zeros_like(touched),state.crossings[-1][-1]))
        state.advance(45)
        y=state.output()
        self.assertFalse(y["violations"].any())
        self.assertLess(y["work"][:,-2:].abs().max().item(),2e-6)

    def test_sensor_gradients_and_masking(self):
        frames,labels=captured(self.d["x"],9021)
        net=VisualTracker()
        tape=[patches(self.d["x"][:,f.frame],f) for f in frames]
        self.assertTrue(torch.equal(torch.stack([visible_from_pixels(a) for a in tape],1),labels))
        # Tampering with the other sensor must not affect the single-modality paths.
        for mode,k in (("V",1),("D",0)):
            changed=[{name:x.clone() for name,x in elem.items()} for elem in tape]
            for a in changed:
                for key in ("pixels","offset","flux"):
                    a[key][:,:,k]=13.
            with torch.no_grad():
                for x,y in zip(net(tape,mode),net(changed,mode)):
                    self.assertTrue(all(torch.equal(i,j) for i,j in zip(x,y)))
        out=net(tape,"VD")
        self.assertEqual(len(out),4)
        self.assertTrue(torch.equal(out[0][0],net(tape[:2],"VD")[0][0]))
        out[-1][0].square().mean().backward()
        for child in (net.scan,net.time):
            self.assertGreater(sum(abs(p.grad).sum().item() for p in child.parameters() if p.grad is not None),0.)

    @torch.no_grad()
    def test_blank_duplicate_and_future_truth(self):
        temp={k:v.clone() for k,v in self.d.items()}
        temp["x"][:,33:]=float("nan")
        temp["v"].fill_(float("nan"))
        temp["first"][temp["first"]>128]=129
        for a,b in zip(self.prefix,prior_view(temp)):
            self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
        x=self.prefix[0]["x"][:,-1]
        frames,_=captured(self.d["x"],9021)
        z=VideoInput(x,frames[0],VisualTracker().eval(),"VD")
        blank=CameraFrame(36,torch.full_like(frames[1].rgb,18),torch.zeros_like(frames[1].depth))
        packet=z.packet(self.m,x,blank)
        self.assertFalse(packet.xy.any() or packet.seen.any() or packet.known.any())
        with self.assertRaises(ValueError):
            z.packet(self.m,x,blank)
        with self.assertRaises(ValueError):
            patches(x,replace(blank,rgb=blank.rgb.float()))

    @torch.no_grad()
    def test_virtual_impact(self):
        m=Mesh3()
        batch=cases(m,"dev",0,1)
        p=model_inputs(batch)
        self.assertEqual(set(p),{"x","v","category","materials","mass"})
        y=evolve(m,p)
        ref=replay(m,{k:v[0].numpy() for k,v in batch.items()})
        np.testing.assert_allclose(y["x"][0].numpy(),ref["x"],atol=.0002,rtol=0)
        np.testing.assert_array_equal(y["first"][0].numpy(),ref["first"])
        self.assertEqual(float(y["hit"][0]),ref["hit"])
        net=VolumeTransformer().eval()
        mat=p["materials"]
        torch.testing.assert_close(net.encode(mat),net.encode(mat.flip(1)).flip(1),atol=.0001,rtol=1e-5)
        miss=evolve(m,model_inputs(cases(m,"miss",0,1)),net)
        self.assertFalse(miss["impulse"].any() or (miss["first"]<=160).any())
        baseline=evolve(m,p,net)
        rotation=p["x"].new_tensor([-1.,1.,-1.])
        rot=evolve(m,dict(p,x=p["x"]*rotation,v=p["v"]*rotation),net)
        self.assertTrue(torch.equal(rot["first"],baseline["first"]))
        torch.testing.assert_close(rot["x"],baseline["x"]*rotation,atol=.0001,rtol=0.)
        self.assertFalse(baseline["violations"].any())
        self.assertGreater(float(baseline["impulse"][0]),0.)


if __name__=="__main__":
    unittest.main()
