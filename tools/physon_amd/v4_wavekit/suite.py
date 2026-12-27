"""Offline research entry point for the FT8, FT9 and FT10 models."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import shutil
import sys
import numpy as np
import torch

HOME=Path(__file__).resolve().parent
TIMES=(32,36,40,44,48)
STAGES=("ft8","ft9","ft10")


def verify(root=HOME):
    if not __debug__:
        raise RuntimeError("Do not disable validation with -O")
    root=Path(root).resolve()
    meta=json.loads((root/"manifest.json").read_text(encoding="utf8"))
    if meta["schema"]!="physon-ft8-10":
        raise ValueError("Bad manifest")
    for name,h in meta["files"].items():
        file=(root/name).resolve()
        if not file.is_relative_to(root) or hashlib.sha256(file.read_bytes()).hexdigest()!=h:
            raise ValueError("Corrupt release file "+name)
    return meta


def load_npz(f):
    with np.load(f,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def decode_movie(file):
    """Read exactly five lossless RGB frames in observation order. No resizing."""
    file=Path(file).resolve(strict=True)
    if file.suffix.lower() not in (".mkv",".mp4",".avi",".mov"):
        raise ValueError("Use a local video container")
    try:
        import cv2
    except ImportError:
        cv2=None
    if cv2 is not None:
        v=cv2.VideoCapture(str(file))
        frames=[]
        try:
            for _ in range(6):
                ok,x=v.read()
                if not ok:
                    break
                frames.append(x[...,::-1].copy())
        finally:
            v.release()
        if len(frames)!=5 or any(x.shape!=(512,512,3) for x in frames):
            raise ValueError("Expected five 512 x 512 frames")
        return np.stack(frames)
    exe=shutil.which("ffmpeg")
    probe=shutil.which("ffprobe")
    if not exe or not probe:
        raise RuntimeError("For video install OpenCV or provide ffmpeg and ffprobe. PNG input only needs Pillow.")
    check=subprocess.run([probe,"-v","error","-select_streams","v:0","-show_entries","stream=width,height",
                          "-of","csv=p=0",str(file)],capture_output=True,text=True,check=True)
    if check.stdout.strip()!="512,512":
        raise ValueError("Invalid video dimensions")
    data=subprocess.run([exe,"-v","error","-i",str(file),"-an","-frames:v","6","-f","rawvideo","-pix_fmt","rgb24","-"],
                        capture_output=True,check=True).stdout
    if len(data)!=5*512*512*3:
        raise ValueError("Expected five frames")
    return np.frombuffer(data,dtype=np.uint8).reshape(5,512,512,3).copy()


def load_camera(folder,mode,video=None):
    from PIL import Image
    folder=Path(folder)
    if mode=="D":
        rgb=np.full((5,512,512,3),18,dtype=np.uint8)
    elif video is not None:
        rgb=decode_movie(video)
    else:
        rgb=np.stack([np.asarray(Image.open(folder/f"rgb_{f}.png").convert("RGB")) for f in TIMES])
    if mode in ("S","V"):
        depth=np.zeros((5,512,512),np.int32)
    else:
        depth=np.stack([np.asarray(Image.open(folder/f"depth_{f}.png")) for f in TIMES])
        if depth.dtype.itemsize<2 or depth.min()<0 or depth.max()>65535:
            raise ValueError("Depth must be an integer range image with 1/1024 unit precision")
        depth=depth.astype(np.int32)
    if rgb.shape!=(5,512,512,3) or depth.shape!=(5,512,512):
        raise ValueError("Image resolution or frame count mismatch")
    return rgb[None],depth[None]


class Suite:
    def __init__(self,seed=101,device="cpu",fast=False,root=HOME):
        self.root=Path(root).resolve()
        self.meta=verify(self.root)
        if device not in ("cuda","cpu") or (device=="cuda" and not torch.cuda.is_available()):
            raise ValueError("Choose a supported device")
        if seed not in range(101,109):
            raise ValueError("Use a trained seed in 101..108")
        self.seed=seed
        self.fast=fast
        self.device=torch.device(device)
        if device=="cpu":
            torch.set_num_threads(min(4,torch.get_num_threads()))
        sys.path[0:0]=[str(self.root/k) for k in ("model","frozen","frozen/engine")]
        import stream7,world4,engine7,state8,camera9,tracker9,bodies10,dynamics10,material10
        for module in (stream7,world4,engine7,state8,camera9,tracker9,bodies10,dynamics10,material10):
            if not Path(module.__file__).resolve().is_relative_to(self.root):
                raise RuntimeError("Please run from a fresh interpreter without research imports")
        world4.strict()
        self.stream=stream7
        self.engine=engine7
        self.confidence=state8
        self.camera=camera9
        self.optics=tracker9
        self.volume=bodies10
        self.solid=dynamics10
        self.model3=material10
        self.core=None
        self.visual={}
        self.solid_model=None

    def tensor(self,x,dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(x),dtype=dtype,device=self.device).clone()

    def learned(self,net,name):
        src=self.root/"weights"/name
        net.load_state_dict(torch.load(src,map_location="cpu",weights_only=True),strict=True)
        return net.eval().requires_grad_(False).to(self.device)

    @torch.no_grad()
    def start(self,prefix,kind):
        b=self.stream.check_prefix(prefix)
        if self.fast and b!=64:
            raise ValueError("Accelerated 2-D requires 64 cases")
        if self.core is None:
            self.core=self.stream.Predictor(self.root/"frozen","FT2",self.seed,"HR",self.device.type,self.fast)
        p=self.core
        p.b=b
        d={k:self.tensor(x,torch.int16 if k=="first" else torch.float32) for k,x in prefix.items()}
        d["axis"]=torch.einsum("nj,bkj->bnk",p.mesh.ref,d["A"])
        view=p.sensor.prior_view(d)
        p.world=self.confidence.ConfidenceWorld(p.mesh,p.core,p.obs,*view,kind,p.config,
                                              tuple(self.meta["confidence"]["values"]))
        self.camera_stream=None
        return self

    @torch.no_grad()
    def frame(self,t,rgb,depth,mode="VD"):
        p=self.core
        if p is None or mode not in ("S","V","D","VD","A"):
            raise ValueError("Call start first and select a camera model")
        if t not in TIMES or rgb.dtype!=np.uint8 or depth.dtype.kind not in "iu" or depth.min()<0 or depth.max()>65535:
            raise ValueError("Bad sensor time or pixel representation")
        frame=self.camera.CameraFrame(t,self.tensor(rgb,torch.uint8),self.tensor(depth,torch.int32))
        frame.validate(p.b)
        if t==32:
            if self.camera_stream is not None or p.world.frame!=32:
                raise ValueError("The calibration frame must arrive first and exactly once")
            if mode!="A" and mode not in self.visual:
                self.visual[mode]=self.learned(self.optics.VisualTracker(),f"cam{mode}_{self.seed}.pt")
            self.camera_stream=self.optics.VideoInput(p.world.x,frame,self.visual.get(mode),mode)
            return None
        if self.camera_stream is None or self.camera_stream.mode!=mode or t<=p.world.frame:
            raise ValueError("Require the correct calibration and strictly increasing frame times")
        p.advance(t)
        packet=self.camera_stream.packet(p.mesh,p.world.x,frame)
        p.world.observe(packet)
        return packet

    @torch.no_grad()
    def finish(self):
        p=self.core
        if p is None:
            raise RuntimeError("No active trajectory")
        if p.world.frame<64:
            p.advance(64)
        y=p.result()
        w=p.world
        values=w.output()
        y.update(work=values["work"].cpu().numpy(),work_labels=np.array(self.confidence.WORK),
                 pending=w.pending.cpu().numpy(),suspicion=w.q.cpu().numpy(),mode=np.array(w.kind))
        if w.anchors:
            for i,k in enumerate(("confidence_history","tentative_history","first_history")):
                y[k]=torch.stack([w.anchors[f][i] for f in w.anchors],1).cpu().numpy()
            y["released"]=torch.stack([r for _,_,r in w.crossings],1).cpu().numpy()
        return y

    def observe(self,prefix,packets,policy="ENERGY"):
        self.start(prefix,policy)
        if policy!="OPEN":
            for p in packets:
                self.core.advance(p["frame"])
                self.core.observe(**p)
        return self.finish()

    def track(self,prefix,rgb,depth,mode="VD",policy="HR"):
        self.start(prefix,policy)
        if rgb.shape!=(self.core.b,5,512,512,3) or depth.shape!=(self.core.b,5,512,512):
            raise ValueError("Expected a batch of five camera frames")
        obs=[]
        for j,f in enumerate(TIMES):
            packet=self.frame(f,rgb[:,j],depth[:,j],mode)
            if packet is not None:
                obs.append(packet)
        out=self.finish()
        out.update(camera=np.array(mode),seen=torch.stack([p.seen for p in obs],1).cpu().numpy(),
                   tracked=torch.stack([p.xy for p in obs],1).cpu().numpy())
        return out

    @torch.no_grad()
    def impact(self,state,path="multi"):
        if set(state)!={"x","v","category","materials","mass"}:
            raise ValueError("Use only position, velocity, labels, material descriptors and mass")
        if path not in ("multi","homogeneous","ghost","uncut"):
            raise ValueError("Unrecognized contact ablation")
        m=self.volume.Mesh3(self.device)
        b=len(state["x"])
        if not 1<=b<=64:
            raise ValueError("Use 1 to 64 scenes")
        for k,shape in dict(x=(b,m.n,3),v=(b,m.n,3),category=(b,m.n),mass=(b,m.n),materials=(b,2,2)).items():
            x=state[k]
            if x.shape!=shape or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
                raise ValueError(k)
        if not np.isin(state["category"],(0,1)).all() or state["mass"].min()<=0 or state["materials"].min()<0 or state["materials"].max()>1:
            raise ValueError("Invalid material or mass")
        d={k:self.tensor(v,torch.long if k=="category" else torch.float32) for k,v in state.items()}
        if self.solid_model is None:
            self.solid_model=self.learned(self.model3.VolumeTransformer(),f"volume_{self.seed}.pt")
        y=self.solid.evolve(m,d,self.solid_model,path)
        result={k:v.cpu().numpy() for k,v in y.items() if torch.is_tensor(v)}
        result.update(dt=np.array(self.volume.DT),axis_a=m.a.cpu().numpy(),axis_b=m.b.cpu().numpy(),
                      first_body=np.array(m.bound),seed=np.array(self.seed),path=np.array(path))
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--stage",choices=STAGES,default="ft9")
    parser.add_argument("--seed",type=int,default=101)
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    parser.add_argument("--fast",action="store_true")
    parser.add_argument("--input",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--images",type=Path)
    parser.add_argument("--video",type=Path)
    parser.add_argument("--mode",choices=("S","V","D","VD","A"),default="VD")
    parser.add_argument("--policy",choices=("HR","HOLD","REVISE","ENERGY","OPEN"))
    parser.add_argument("--body",choices=("multi","homogeneous","ghost","uncut"),default="multi")
    args=parser.parse_args()
    if args.check:
        print("PASS",len(verify()["files"]),"release files")
        return
    out=args.output or Path(args.stage+"_result.npz")
    if out.exists():
        raise FileExistsError(out)
    s=Suite(args.seed,args.device,args.fast)
    if args.stage=="ft10":
        y=s.impact(load_npz(args.input or HOME/"sample/volume.npz"),args.body)
    elif args.stage=="ft8":
        prefix,series=s.stream.read_stream(args.input or HOME/"sample/observed.npz")
        y=s.observe(prefix,series,args.policy or "ENERGY")
    else:
        prefix=load_npz(args.input or HOME/"sample/start.npz")
        if args.policy=="OPEN":
            raise ValueError("Use ft8 --policy OPEN for no camera")
        rgb,depth=load_camera(args.images or HOME/"sample",args.mode,args.video)
        y=s.track(prefix,rgb,depth,args.mode,args.policy or "HR")
    with out.open("xb") as f:
        np.savez_compressed(f,**y)
    print("Saved",out,"trajectory shape",y["x"].shape,"violations",y["violations"].tolist())


if __name__=="__main__":
    main()
