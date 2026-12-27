"""Public stream format tests. No real measurement files or checkpoints required."""
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
from dataclasses import dataclass
from stream7 import check_prefix,read_stream,route,Predictor


def example():
    return dict(x=np.zeros((1,33,1600,2),np.float32),first=np.full((1,15130),257,np.int16),
                A=np.eye(2,dtype=np.float32)[None],rate=np.array([.072]),ramp=np.array([5.2]))


def series():
    bits=np.zeros((1,2,15130),bool)
    return dict(times=np.array([36,48]),xy=np.zeros((1,2,1600,2),np.float32),
                seen=np.ones((1,2,1600),bool),broken=bits,known=bits)


class Format(unittest.TestCase):
    def test_reject_truth(self):
        self.assertEqual(check_prefix(example()),1)
        for key in ("damage","k","axis","v","target","trajectory"):
            z=example()
            z[key]=np.zeros(1)
            with self.assertRaises(ValueError):
                check_prefix(z)
        z=example()
        z["x"][0,1,15]=np.nan
        with self.assertRaises(ValueError):
            check_prefix(z)

    def test_break_cutoff(self):
        for value in (-1,129,150,256,258):
            p=example()
            p["first"][0,901]=value
            with self.assertRaises(ValueError):
                check_prefix(p)
        for value in (0,80,128,257):
            p=example()
            p["first"][0,901]=value
            self.assertEqual(check_prefix(p),1)

    def test_files_and_schedule(self):
        with tempfile.TemporaryDirectory() as root:
            f=Path(root)/"partial.npz"
            np.savez(f,**example(),**series())
            fields,seq=read_stream(f)
            self.assertEqual([r["frame"] for r in seq],[36,48])
            for pair in ([36,36],[40,36],[44,53],[39,48],[32,33]):
                np.savez(f,**example(),**dict(series(),times=np.array(pair)))
                with self.assertRaises(ValueError):
                    read_stream(f)

    def test_mask_before_delivery(self):
        api=object.__new__(Predictor)
        api.b=1
        api.device="cpu"
        calls=[]
        api.world=SimpleNamespace(observe=calls.append)
        api.sensor=SimpleNamespace(Packet=lambda *fields:fields)
        x=np.zeros((1,1600,2),np.float32)
        s=np.ones((1,1600),bool)
        with self.assertRaises(ValueError):
            api.observe(36,x,s,known=np.zeros((1,15130),bool))
        x[:,1]=np.nan
        s[:,1]=False
        api.observe(36,x,s)
        self.assertEqual(float(calls[0][2].abs().sum()),0.)
        self.assertFalse(calls[0][3].any() or calls[0][4].any())

    def test_modes(self):
        @dataclass
        class Rule:
            stiffness:float=.65
            missed:float=.7
            failure:float=.2
            cut:float=.75
        q=Rule()
        self.assertEqual(route("HR",q),("RISK",q))
        self.assertEqual(route("H",q),("M",q))
        self.assertEqual(route("GR",q),("RISK",q))
        self.assertEqual(route("IR",q)[1].stiffness,0.)
        self.assertEqual(route("LAST-HR",q)[1].stiffness,0.)
        with self.assertRaises(ValueError):
            route("unknown",q)


if __name__=="__main__":
    unittest.main()
