"""FT8R additional policies and their direct connection to the RGB-D adapter."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from suite import Suite,HOME,verify,load_camera,load_npz


def inspect(root=HOME):
    base=verify(root)
    record=json.loads((root/"revision.json").read_text(encoding="utf8"))
    for name,h in record["files"].items():
        f=(root/name).resolve()
        if not f.is_relative_to(root) or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError("Revision checksum failed: "+name)
    if record["base"]!=base["lock"]:
        raise ValueError("Mismatched base model")
    return record


class RevisedSuite(Suite):
    @torch.no_grad()
    def start(self,prefix,kind):
        if kind not in ("SHARP","LATCH"):
            return super().start(prefix,kind)
        record=inspect(self.root)
        super().start(prefix,"HR")
        from revision8 import RevisedWorld
        p=self.core
        d={k:self.tensor(x,torch.int16 if k=="first" else torch.float32) for k,x in prefix.items()}
        d["axis"]=torch.einsum("nj,bkj->bnk",p.mesh.ref,d["A"])
        p.world=RevisedWorld(p.mesh,p.core,(p.obs,"RISK",p.config),p.sensor.prior_view(d),
                             tuple(record["settings"]),kind=="LATCH")
        return self

    def finish(self):
        result=super().finish()
        if hasattr(self.core.world,"latch"):
            result["mode"]=np.array("LATCH" if self.core.world.latch else "SHARP")
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--stage",choices=("ft8","ft9"),default="ft8")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--policy",choices=("SHARP","LATCH","ENERGY","HR","REVISE","HOLD"),default="LATCH")
    p.add_argument("--input",type=Path)
    p.add_argument("--video",type=Path)
    p.add_argument("--images",type=Path,default=HOME/"sample")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.check:
        meta=inspect()
        print("PASS",meta["settings"],"revision and base checksums")
        return
    dst=a.output or Path(f"{a.policy}_{a.stage}.npz")
    if dst.exists():
        raise FileExistsError(dst)
    world=RevisedSuite(a.seed,a.device)
    if a.stage=="ft8":
        prefix,packets=world.stream.read_stream(a.input or HOME/"sample/observed.npz")
        y=world.observe(prefix,packets,a.policy)
    else:
        prefix=load_npz(a.input or HOME/"sample/start.npz")
        rgb,z=load_camera(a.images,"VD",a.video)
        y=world.track(prefix,rgb,z,"VD",a.policy)
    with dst.open("xb") as f:
        np.savez_compressed(f,**y)
    print(dst,y["mode"],y["x"].shape,y["violations"].tolist())


if __name__=="__main__":
    main()
