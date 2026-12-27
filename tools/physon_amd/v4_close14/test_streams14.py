"""Non-test CPU microcases for all four experiments, no weights or cloud dependencies."""
from pathlib import Path
import sys
import os
import unittest
import numpy as np
import torch

SRC=Path(__file__).resolve().parent
sys.path[1:1]=[str(SRC.parent/("v4_"+k)) for k in ("refine","fusion","revision","wave","ft7d","ft7c","ft7b",
                                                     "observer","motion","sensor","confirm","window","ft")]
for key in "W S FT FS F5 K5 F6 K6 F7 K7 F7B K7B F7C K7C FA FM P32 S32 PR SR FW WS FV VS F7D K7D A89 WX SXW".split():
    os.environ.setdefault(key,str(SRC))
from test_ft import local_mesh,prepare_mesh,one,FullTransformer
from observer7 import Observer,prior_view
from inputs7 import compress,materials,original
from pilot7 import packets
from engine7 import Policy
from memory11 import MaterialTime,propagate,CANDIDATES
from revision8 import advance
from adjust14 import forecast11,Engagement,interrupted,forecast12,pool
from restore12 import RobustVision
from raster9 import captured
from camera9 import CameraFrame
from bodies10 import cases,model_inputs
from dynamics10 import evolve
from scenes13 import scene
from material10 import VolumeTransformer
from volume13 import Mesh3,Chamber,masks,hypotheses,reference
from rig13 import Rig,ImageSet,raster
from observer13 import MultiView,Stream3,predict
from belief14 import Evidence


class Mechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(410)
        cls.mesh=Mesh3()
        cls.rig=Rig(cls.mesh)
        cls.model=VolumeTransformer().eval()
        cls.observer=MultiView().eval()
        cls.initial=scene(cls.mesh,13,"dev",0,2)[0]

    @torch.no_grad()
    def test_no_observer_equals_original_solver(self):
        d=model_inputs(cases(self.mesh,"dev",0,2))
        a=evolve(self.mesh,d)
        b=reference(self.mesh,dict(d,absent=torch.zeros(2,self.mesh.e,dtype=torch.bool)))
        for k in ("x","v","contact","first","hit","impulse","energy"):
            self.assertTrue(torch.equal(a[k],b[k]),k)
        self.assertFalse(b["violations"].any())

    @torch.no_grad()
    def test_measurement_cannot_see_hidden_inputs(self):
        m=self.mesh
        p,state,*_=scene(m,14,"dev",0,1)
        inside,visible,cut=masks(m)
        self.assertEqual((int(inside.sum()),int(visible.sum()),int(cut.sum())),(36,148,49))
        self.assertTrue((state["mass"]==1.18).all())
        self.assertTrue((state["absent"].sum(1)==torch.tensor([0,49,0,49])).all())
        frame=raster(self.rig,state["x"],8,19,copies=4)
        for k in ("rgb","z"):
            v=getattr(frame,k)
            self.assertTrue((v==v[:1]).all())
        with self.assertRaises(ValueError):
            hypotheses(m,dict(p,first=torch.zeros(1,m.e)))
        with self.assertRaises(ValueError):
            hypotheses(m,dict(p,shell=p["shell"].abs()))
        with self.assertRaises(ValueError):
            Chamber(m,dict(state,truth=1),self.model)
        self.assertTrue((p["shell"][:,inside]==-1).all())

    @torch.no_grad()
    def test_no_images_no_jumps_and_early_stop(self):
        s=Stream3(self.rig,self.model,self.observer,self.initial)
        a=raster(self.rig,self.initial["x"],8,100)
        blank=ImageSet(8,torch.zeros_like(a.rgb),torch.zeros_like(a.z))
        s.frame(blank)
        self.assertEqual(float(s.world.net_kin.abs().max()),0.)
        with self.assertRaises(ValueError):
            s.frame(blank)
        with self.assertRaises(ValueError):
            s.frame(ImageSet(32,a.rgb[:1],a.z[:1]))
        self.assertEqual(s.last,8)
        first=s.finish()
        other=predict(self.rig,self.model,None,self.initial,[],"open")
        for k in ("x","v","hit","first","impulse"):
            self.assertTrue(torch.equal(first[k],other[k]))
        with self.assertRaises(ValueError):
            s.finish()

    @torch.no_grad()
    def test_contact_updates_and_missing_sensor(self):
        obs=Engagement(self.observer,(.6,.6,1.,1.))
        s=Stream3(self.rig,self.model,obs,self.initial)
        a=raster(self.rig,self.initial["x"],8,123)
        b=interrupted([a])[0]
        self.assertFalse(b.rgb[:,0].any() or b.z[:,0].any())
        s.frame(b)
        self.assertFalse(s.tracks[-1][3][:,:,0].any())
        other=Chamber(self.mesh,self.initial,self.model)
        s.world.advance(9)
        other.advance(9)
        self.assertGreater((s.world.x-other.x).abs().max().item(),0.)
        s.world.advance(12)
        self.assertLess(s.world.res.max().item(),2e-5)
        self.assertGreater(s.world.paid_p.abs().max().item(),0.)

    def test_temporal_and_view_attention(self):
        t=torch.randn(3,8,2,3,20)
        t[...,3]=1
        t[...,16]=.62
        y,weight=self.observer(t)
        torch.testing.assert_close(weight.sum(-1),torch.ones_like(weight[...,0]))
        moved=t.clone()
        moved[:,4:]*=3
        torch.testing.assert_close(y[:,:4],self.observer(moved)[0][:,:4],rtol=0,atol=0)
        torch.testing.assert_close(y,self.observer(t[:,:,:,[1,2,0]])[0],rtol=1e-5,atol=1e-6)
        y.square().sum().backward()
        for block in (self.observer.key,self.observer.temporal):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in block.parameters() if p.grad is not None),0.)

    def test_bank_symmetry_and_uninformative_prior(self):
        h=torch.rand(2,8,4,3,10)
        model=Evidence().eval()
        a=model(h)
        perm=[1,3,2,0]
        torch.testing.assert_close(a[:,:,perm],model(h[:,:,perm]),atol=2e-6,rtol=1e-5)
        moved=h.clone()
        moved[:,3:]+=1.
        torch.testing.assert_close(a[:,:3],model(moved)[:,:3],atol=0,rtol=0)
        eq=model(torch.zeros_like(h))
        p=pool({"learned":eq,"explicit":torch.zeros_like(eq)},(1.,.9))
        torch.testing.assert_close(p,torch.full_like(p,.25))
        a.square().mean().backward()
        for child in (model.time,model.world,model.view):
            self.assertGreater(sum(v.grad.abs().sum().item() for v in child.parameters() if v.grad is not None),0.)


class Sheets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(88)
        cls.m=prepare_mesh(local_mesh())
        z=one(cls.m,"dev",0,1)
        params={k:v[:1] for k,v in original("dev").items()}
        cls.d=compress(z,materials(z["material_id"].tolist(),params),z["mode"],"dev",0)
        cls.prefix=prior_view(cls.d)
        cls.trunk=FullTransformer("C").eval()
        cls.entry=(Observer().eval(),"RISK",Policy(missed=.7))

    @torch.no_grad()
    def test_after_stop_cannot_rewrite_observations(self):
        seq=packets(self.m,self.d,True)
        args=(self.m,self.trunk,self.entry,self.prefix,seq)
        net=MaterialTime().eval()
        ref=advance(*args,(1.,.24))
        learned=propagate(*args,net,CANDIDATES[0])
        corrected=forecast11(*args,net,(.65,2.,.60))
        for y in (learned,corrected):
            for k in ("x","v"):
                self.assertTrue(torch.equal(ref[k][:,:17],y[k][:,:17]))
            self.assertFalse((y["cause"]==3).any())
            self.assertLess(y["work"][:,-2:].abs().max().item(),2.e-6)
            self.assertEqual(y["dynamic"].shape,(1,8,4))
        with self.assertRaises(ValueError):
            forecast11(self.m,self.trunk,self.entry,self.prefix,seq[:-1],net,(.65,2.,.60))

    @torch.no_grad()
    def test_camera_velocity_without_depth(self):
        f,_=captured(self.d["x"],91410)
        g=[CameraFrame(a.frame,a.rgb,torch.zeros_like(a.depth)) for a in f]
        tracker=RobustVision().eval()
        run=lambda a:forecast12(self.m,self.trunk,self.entry,self.prefix,a,tracker,(.0065,.85))
        x=run(f)
        y=run(g)
        self.assertTrue(torch.equal(x["x"],y["x"]) and torch.equal(x["first"],y["first"]))
        self.assertTrue((y["confidence"]>0).all() and (y["confidence"][...,1]<=1.).all())


if __name__=="__main__":
    unittest.main()
