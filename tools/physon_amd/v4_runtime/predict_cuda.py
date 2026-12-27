"""Opt-in FP32 FT2 accelerator for the hardware and batch shapes verified in FT4/FT4M."""
from pathlib import Path
import sys
import argparse
from predict_ft import Predictor,read_case,validate,inspect_bundle,HOME,torch,np


class CudaPredictor(Predictor):
    def __init__(self,root=HOME,seed=101,batch=1):
        super().__init__(root,"ft2",seed,"cuda")
        import triton
        runtime=self.index["acceleration"]
        actual=[torch.cuda.get_device_name(),str(torch.__version__),str(torch.version.cuda),str(triton.__version__)]
        if actual!=runtime["environment"]:
            raise RuntimeError("Unverified hardware or libraries. Use predict_ft.py for the portable implementation.")
        if batch not in (1,64):
            raise ValueError("Only B1 and B64 are validated. Use predict_ft.py for other batches.")
        import fast_impl,chunked,fused4,compare_fast
        if any(Path(module.__file__).resolve().parent!=Path(root).resolve()/"engine"
               for module in (fast_impl,chunked,fused4,compare_fast)):
            raise RuntimeError("Use an isolated process with the packaged acceleration modules")
        self.batch=batch
        config=runtime["configuration"]
        if batch==64:
            self.net=chunked.chunked(self.net,config,runtime["batch64"])
        else:
            self.net=fast_impl.create(self.net,config)

    def predict(self,case,record_only=False):
        if record_only or len(case["x"])!=self.batch:
            raise ValueError("Use the selected fixed batch and hard writeback, or run predict_ft.py")
        return super().predict(case)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=HOME)
    p.add_argument("--seed",type=int,default=101,choices=range(101,117))
    p.add_argument("--demo",type=int,choices=[19,32],default=19)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.check:
        info=inspect_bundle(a.root)
        print("PASS",len(info["files"]),"files. Required environment",info["acceleration"]["environment"])
        return
    case=read_case(a.input or a.root/f"example_{a.demo}.npz")
    at=validate(case)
    dest=a.output or Path(f"forecast_cuda_{a.seed}_{at//4}.npz")
    if dest.exists():
        raise FileExistsError(dest)
    m=CudaPredictor(a.root,a.seed,len(case["x"]))
    out=m.predict(case)
    with dest.open("xb") as f:
        np.savez_compressed(f,**out)
    print("Saved",dest,"scenes",m.batch,"violations",out["violations"].tolist())


if __name__=="__main__":
    main()
