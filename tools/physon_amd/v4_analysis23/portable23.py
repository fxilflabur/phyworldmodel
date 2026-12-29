"""FT21-23 model interface. Inputs are observations, initial kinematics, public material descriptors and controls."""
from pathlib import Path
import sys,os,hashlib,json,argparse
import numpy as np

HERE=Path(__file__).resolve().parent
PRIMARY="3e6234ccf40324201ca8e5e5bec2ff59436fceb2210b51ef3a776ab9e1ad83ce"
RECOVERY="b4a30f1e9c83e180867ce8a00662eb85c56bfb8626553896d15331e4253c7283"
SENSOR="c3f8f05ab3d84d5bb915033302c726a6be922e0bbca14b15a6cb69c9d044892a"
MATERIAL="98b7023fb3f0a8ea4a0ce65896fcff0f73bf226beca4ad3a6736513ca5cfbe3c"
TRIAL="b5557a9a1fab6526526429ae9f450dd948bc74ecd1c9c9b864542a3928627db4"
MOTION="d203f4616141680f36274bb12b2f7d1d7975c9d7549b666831fe52005a8b48b5"
CAMERA="24b3a72ad7f52827ddfdf1d4966db3846daa027e667d2acf4cc4a590e08305fc"
PAIR="1fbb54896575e505919ea86d1082bbc078f244a23fd0b162ee0ec77bfd5a703f"
MODES=("resume","memory","corrected","events","guarded","protected","timing","revised","materials")


def check():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    files=json.loads((HERE/"inventory.json").read_text(encoding="utf8"))
    for name,digest in files.items():
        f=(HERE/name).resolve()
        if not f.is_relative_to(HERE) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
            raise ValueError("Bad or missing artifact: "+name)
    for v in (PRIMARY,RECOVERY,SENSOR,MATERIAL):
        entry="bundles/"+v[:16]+("/sources.json" if v==PRIMARY else "/manifest.json")
        if files.get(entry)!=v:
            raise ValueError("Unrecognized runtime source")
    for folder,value in (("test",TRIAL),("recovery",MOTION),("robust",CAMERA),("coverage",PAIR)):
        if files.get("private/"+folder+"/lock.json")!=value:
            raise ValueError("Unrecognized settings")
    return files


def boot():
    check()
    os.environ.update(FT_ROOT=str(HERE),FT_PARENT=str(HERE/"physon-followup"),FT_BASE=str(HERE/"bundles"/PRIMARY[:16]))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    for ver in (MATERIAL,SENSOR,RECOVERY,PRIMARY):
        sys.path.insert(0,str(HERE/"bundles"/ver[:16]))


class Session:
    def __init__(self,seed=101,device="cpu"):
        boot()
        import torch
        from common import runtime,read
        self.torch=torch
        self.app=runtime(seed,device)
        self.dev=device
        self.locks={k:read(HERE/"private"/k/"lock.json") for k in ("test","recovery","robust","coverage")}

    def data(self,kind,path=None):
        from common import load
        from rig13 import ImageSet
        from volume13 import DATES
        from probe16 import PULSE
        from writeback import TIMES
        d=load(HERE/"inputs"/(kind+".npz") if path is None else path)
        if str(d["mode"])!=kind:
            raise ValueError("Mismatched sample type")
        times=DATES if kind=="events" else TIMES
        keys=("x","v","shell","materials","mass")
        allowed={*keys,"shape","mode"}
        for prefix,slots in (("survey",PULSE),("cam",times)):
            for t in slots:
                allowed.update({f"{prefix}_{t}_rgb",f"{prefix}_{t}_z"})
        if set(d)!=allowed:
            raise ValueError("Only declared public inputs and camera values may be supplied")
        m,rig,cut=self.app.primary.domain(d["shape"])
        p=self.app.primary.public(m,{k:d[k] for k in keys})
        def packet(prefix,t):
            return ImageSet(t,*(self.torch.as_tensor(d[f"{prefix}_{t}_{k}"],device=m.device) for k in ("rgb","z")))
        return m,rig,cut,p,[packet("survey",t) for t in PULSE],[packet("cam",t) for t in times]

    def initial(self,kind,path=None):
        from common import estimate
        from grid19 import ArrayRig
        m,rig,cut,p,survey,images=self.data(kind,path)
        _,z=estimate(self.app,m,rig,p,survey,False)
        if kind=="notch":
            p,z=cut.transplant(m,p,z)
            return cut,ArrayRig(cut),p,z,images
        return m,rig,p,z,images

    def detector(self,m,rig,p,z,guarded=False):
        from weights import trained
        from stream21 import Live
        from guard_s import Guarded
        from learn_s import adapted
        s=self.app.seed
        t=self.locks["test"]
        original=trained("repeat",s,t["weights"],self.dev)
        if guarded:
            policy=self.locks["robust"]
            return Guarded(self.app,m,rig,p,z,original,adapted(s,policy["weights"],self.dev),policy["settings"])
        setting=t["config"]["repeat"]
        return Live(self.app,m,rig,p,z,original,setting["learned"][0],setting["gain"])

    def adjust(self,m,rig,p,z,w,images):
        from tune_r import load_model
        from writeback import inputs,predict,correct
        meta=self.locks["recovery"]
        d=inputs(m,rig,p,z,w,images)
        delta=predict(load_model(self.app.seed,meta["weights"],self.dev),d)
        live=w.live.clone()
        charge=correct(m,p,w,delta,meta["settings"]["learned"])
        assert self.torch.equal(w.live,live)
        return charge

    def state(self,path=None,corrected=False):
        from common import solid
        from memory22 import sequential,clone_state,encode
        m,rig,p,z,pictures=self.initial("base",path)
        world=sequential(m,p,z,solid(self.app))
        if corrected:
            self.adjust(m,rig,p,z,world,pictures)
        return encode(m,p,z,clone_state(world),self.app)

    def rollout(self,mode,path=None):
        with self.torch.no_grad():
            return self._rollout(mode,path)

    def _rollout(self,mode,path):
        from common import solid,load
        from memory22 import decode,drive,suffix
        if mode in ("resume","memory","corrected"):
            z=(self.state(path,mode=="corrected") if mode!="resume" else
               load(path if path else HERE/"inputs/state.npz"))
            m,p,_,w=decode(self.app,z)
            y=suffix(m,w,drive(m,p))
            y["source"]=z["digest"]
        elif mode in ("events","guarded"):
            m,rig,p,z,images=self.initial("events",path)
            engine=self.detector(m,rig,p,z,mode=="guarded")
            for im in images:
                engine.push(im)
            y,audit,_=engine.finish()
            y.update(alarms=audit)
        elif mode in ("protected","timing","revised"):
            from weights import trained
            from reconcile20 import Reconciled
            from timing23 import Clock
            m,rig,p,z,images=self.initial("notch",path)
            net=solid(self.app)
            w=m.world(p,net,z["material"],z["absent"])
            args=(m,w,self.app.primary.model("V"),z,self.app.policy["volume"][1],True)
            if mode=="protected":
                trace=Reconciled(*args).configure(z)
            else:
                offset=trained("breaks",self.app.seed,self.locks["test"]["weights"],self.dev)
                option=self.locks["test"]["config"]["breaks"]["option"] if mode=="timing" else (.2,.05,96)
                trace=Clock(*args).configure(z).attach(offset,option)
            try:
                if mode=="revised":
                    w.advance(80)
                    self.adjust(m,rig,p,z,w,images)
                y=w.finish()
                force,discount=zip(*trace.steps)
                budget=self.torch.stack(trace.log,1)
                assert (budget[...,0]-budget[...,1]).max()<=1.e-4
                y.update(pair=self.torch.stack(force,1),discount=self.torch.stack(discount,1),budget=budget)
            finally:
                w.net,w.m=trace.inner,trace.base
                trace.w=None
        elif mode=="materials":
            from materials_c import network
            if path:
                inputs=load(path)
                if set(inputs)!={"materials"}:
                    raise ValueError("Expected two material descriptors per specimen")
                mat=inputs["materials"]
            else:
                mat=np.array([[[.95,.98],[.1,.02]]],np.float32)
            if mat.ndim!=3 or mat.shape[1:]!=(2,2) or not np.isfinite(mat).all() or mat.min()<0 or mat.max()>1:
                raise ValueError("Expected finite B x 2 x 2 material descriptors in the unit interval")
            values=self.torch.as_tensor(mat,dtype=self.torch.float32,device=self.dev)
            return {a:network(self.app,a,self.locks["coverage"]["weights"]).encode(values)
                    for a in ("original","narrow","broad")}
        else:
            raise ValueError(mode)
        assert not y["violations"].any() and y["residual"].max()<=2.e-5
        return {k:v for k,v in y.items() if self.torch.is_tensor(v) or isinstance(v,np.ndarray)}

    def selfcheck(self):
        from common import load
        from memory22 import decode
        with self.torch.no_grad():
            state=self.state(corrected=True)
            m,p,z,w=decode(self.app,state)
            tamper={k:v.copy() for k,v in state.items()}
            tamper["state_v"].flat[0]+=.01
            try:
                decode(self.app,tamper)
            except ValueError:
                pass
            else:
                raise AssertionError("Altered state accepted")
            m,rig,p,z,pictures=self.initial("events")
            stream=self.detector(m,rig,p,z,True)
            for packet in (pictures[1],pictures[0],pictures[0]):
                try:
                    stream.push(packet)
                except ValueError:
                    assert packet.step==20 or len(stream.rows)==1
            assert len(stream.rows)==1
            reference=load(HERE/"inputs/uninterrupted.npz")
            for mode in MODES:
                if mode=="resume" and self.app.seed!=101:
                    continue
                y=self.rollout(mode)
                for k,v in y.items():
                    if self.torch.is_tensor(v):
                        assert v.isfinite().all(),(mode,k)
                if mode=="resume":
                    difference=float(np.abs(y["x"].cpu().numpy()-reference["x"]).max())
                    assert difference<2.e-4
                    print("resume-coordinate-max",difference)
                print("PASS",mode,len(y),tuple(y["x"].shape) if "x" in y else tuple(y["broad"].shape),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--task",choices=(*MODES,"save","save-corrected"))
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--test",action="store_true")
    a=p.parse_args()
    if a.check:
        print("OK",len(check()))
        return
    api=Session(a.seed,a.device)
    if a.test:
        api.selfcheck()
        return
    if not a.task or not a.out or a.out.exists():
        p.error("Choose a task and unused output path")
    with api.torch.no_grad():
        if a.task.startswith("save"):
            data=api.state(a.input,a.task=="save-corrected")
        else:
            data=api.rollout(a.task,a.input)
    from common import save
    save(a.out,data)
    print("SAVED",a.task,len(data),a.out.name)


if __name__=="__main__":
    main()
