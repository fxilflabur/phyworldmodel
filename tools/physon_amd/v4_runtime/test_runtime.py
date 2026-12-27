"""The standalone loader rejects future failure times and unexpected measurement fields."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from predict_ft import validate,read_case


def example(t=33):
    return dict(x=np.zeros((1,t,1600,2),np.float32),damage=np.zeros((1,t,15130),np.float16),
                first=np.full((1,15130),257,np.int16),A=np.eye(2,dtype=np.float32)[None],
                rate=np.array([.062],np.float32),ramp=np.array([5.2],np.float32))


class PublicPrefix(unittest.TestCase):
    def test_origins(self):
        for frames in (20,33):
            case=example(frames)
            at=4*(frames-1)
            case["first"][0,10]=at
            case["damage"][0,-1,10]=1
            self.assertEqual(validate(case),at)
            case["first"][0,10]=at+1
            with self.assertRaises(ValueError):
                validate(case)
        with self.assertRaises(ValueError):
            validate(example(34))

    def test_prefix_fields(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"case.npz"
            v=example()
            np.savez(p,**v)
            self.assertEqual(validate(read_case(p)),128)
            for k in ("v","critical","true_first","future","axis"):
                np.savez(p,**v,**{k:np.zeros(1)})
                with self.assertRaises(ValueError):
                    read_case(p)
            del v["damage"]
            with self.assertRaises(ValueError):
                validate(v)

    def test_invalid_values(self):
        for key in ("rate","x","ramp","A","damage"):
            v=example()
            v[key].flat[0]=np.nan
            with self.assertRaises(ValueError):
                validate(v)
        for n in (-1,1.1,.05):
            v=example()
            v["damage"][0,1,0]=n
            with self.assertRaises(ValueError):
                validate(v)

    def test_broken_link_persists(self):
        case=example()
        case["first"][0,4]=0
        with self.assertRaises(ValueError):
            validate(case)
        case["damage"][0,:,4]=1.
        self.assertEqual(validate(case),128)
        case["ramp"][0]=0.
        with self.assertRaises(ValueError):
            validate(case)


if __name__=="__main__":
    unittest.main()
