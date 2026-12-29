"""One inference API for a variable number of physical materials. Only public observations are accepted."""
import os,sys,json,hashlib,argparse
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("KIT24",HERE)).resolve()
PINS={"primary":"a4d55d952b934c441c70199a75089fb73b2ec11f8416b41b317651d880bfe317",
      "revision":"73f249758e5bec722b921ed8ecc205717c17fe9596c80d10348daa8f4fd807fb"}


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    index=json.loads((BASE/"inventory.json").read_text(encoding="utf8"))
    for name,value in index.items():
        path=(BASE/name).resolve()
        if not path.is_relative_to(BASE) or hash_file(path)!=value:
            raise ValueError("Mismatch: "+name)
    for role,pin in PINS.items():
        if index["private/"+role+".json"]!=pin:
            raise ValueError("Wrong frozen study")
    return index


def boot():
    check()
    os.environ.update(RUN24=str(BASE),FT_ROOT=str(BASE/"parent"),FT_PARENT=str(BASE/"parent"/"physon-followup"))
    sys.path.insert(0,str(BASE/"source/864b184ca3992f76"))
    sys.path.insert(0,str(BASE/"source/0c3d97929a31a2a1"))
    sys.path.insert(0,str(HERE))


class Engine:
    def __init__(self,seed=101,device="cpu",method="refined"):
        boot()
        import torch
        from env24 import runtime,read
        self.torch=torch
        self.app=runtime(seed,device)
        from train24 import load_model
        from update24 import materialize
        self.settings=read(BASE/"private/revision.json")
        self.prior=read(BASE/"private/primary.json")
        if method not in ("refined","set","slot","control"):
            raise ValueError("Unsupported model")
        self.method=method
        self.initial=load_model(seed,"slot" if method=="slot" else "set",device,self.prior)
        if method in ("refined","control"):
            self.refiner=materialize(seed,"residual" if method=="refined" else "original",device,self.settings)
        self.device=self.app.device

    def sample(self,path):
        from rig13 import ImageSet
        from probe16 import PULSE
        from world24 import PUBLIC
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!={"shape","active",*PUBLIC,*[f"{t}_{key}" for t in PULSE for key in ("rgb","depth")]}:
                raise ValueError("Only the public kinematics, visible labels, active catalog and sensor packets may enter")
            tensor=lambda k:self.torch.as_tensor(z[k].copy(),device=self.device)
            p={k:tensor(k) for k in PUBLIC}
            m,rig,_=self.app.app.primary.domain(z["shape"])
            images=[ImageSet(t,tensor(f"{t}_rgb"),tensor(f"{t}_depth")) for t in PULSE]
            return m,rig,p,images,tensor("active")

    def infer(self,m,rig,p,images,active):
        from world24 import observe
        from network24 import predict,make_features
        from signals24 import basis
        from update24 import reconsider
        from names24 import unique_vocab,report_mass
        with self.torch.no_grad():
            q,order=unique_vocab(m,p,active)
            net=self.app.physics
            signal=observe(m,rig,q,net,images)
            initial=basis(m,q,net,signal)
            name="slot" if self.method=="slot" else "set"
            z=predict(m,self.initial,make_features(m,q,signal,initial),*self.prior["policy"][name])
            if self.method in ("refined","control"):
                alt="residual" if self.method=="refined" else "original"
                z=reconsider(m,net,q,signal,z,self.refiner,self.settings["policy"][alt],
                             initial if self.method=="control" else None)
            return q,z,report_mass(z["prob"],order),order

    def predict(self,sample,checkpoint=False):
        from world24 import simulate
        from checkpoint24 import encode
        from env24 import numpy
        m,rig,p,images,active=sample
        q,z,external,mapping=self.infer(m,rig,p,images,active)
        with self.torch.no_grad():
            result=simulate(m,q,self.app.physics,z,False,checkpoint)
            if checkpoint:
                return encode(self.app,m,q,z,result["state"])
            rows={k:numpy(v) for k,v in result.items() if self.torch.is_tensor(v)}
            rows.update(external=numpy(external),classes=numpy(mapping),posterior=numpy(z["prob"]),
                        gaps=numpy(z["gaps"]),absent=numpy(z["absent"]),core=numpy(m.core),
                        axis_a=numpy(m.a),axis_b=numpy(m.b),step=np.arange(0,161,4))
            return rows

    def restore(self,state,reverse=False):
        from checkpoint24 import exchange,resume
        from env24 import numpy
        with self.torch.no_grad():
            if reverse:
                b,k=state["p_materials"].shape[:2]
                perm=self.torch.arange(k-1,-1,-1,device=self.device)[None].expand(b,-1)
                state=exchange(self.app,state,perm)
            y=resume(self.app,state)
            return {k:numpy(v) for k,v in y.items() if self.torch.is_tensor(v)}

    def test(self,cases):
        from world24 import relabel
        from checkpoint24 import exchange
        from names24 import reidentify,unique_vocab
        from env24 import numpy
        torch=self.torch
        for name in cases:
            item=self.sample(BASE/"inputs"/(name+".npz"))
            m,rig,p,views,active=item
            b,k=active.shape
            x=self.predict(item)
            perm=torch.arange(k-1,-1,-1,device=self.device)[None].expand(b,-1)
            alt,flag,code=reidentify(m,p,active,perm)
            v=self.predict((m,rig,alt,views,flag))
            inv=perm.argsort(1)
            aligned=v["external"].take(numpy(inv[0]),axis=-1)
            mass=float(abs(x["external"]-aligned).max())
            delta=float(abs(x["x"]-v["x"]).max())
            assert mass<=2.e-6 and delta<=1.e-5 and np.array_equal(x["first"],v["first"])
            record=self.predict(item,True)
            y=self.restore(record,True)
            err=float(abs(y["x"]-x["x"][:,21:]).max())
            assert err<=1.e-5 and np.array_equal(x["first"],y["first"])
            # Tampering and knowledge of a hidden row are rejected.
            changed={k:v.copy() for k,v in record.items()}
            changed["s_live"].flat[0]=not changed["s_live"].flat[0]
            try:
                self.restore(changed)
            except ValueError:
                pass
            else:
                raise AssertionError("State tampering accepted")
            wrong=dict(p,shell=p["shell"].clone())
            wrong["shell"][:,m.core[0]]=0
            try:
                unique_vocab(m,wrong,active)
            except ValueError:
                pass
            else:
                raise AssertionError("Hidden label accepted")
            print("VERIFIED",self.app.seed,name,k,x["posterior"].shape[-1],mass,delta,err,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=("predict","save","resume","exchange"),default="predict")
    p.add_argument("--method",choices=("refined","set","control","slot"),default="refined")
    p.add_argument("--sample",default="trio",choices=("base","tie","trio","long","five","aliases","blank"))
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--check",action="store_true")
    p.add_argument("--test",action="store_true")
    a=p.parse_args()
    if a.check:
        print("OK",len(check()))
        return
    net=Engine(a.seed,"cpu",a.method)
    if a.test:
        if a.method not in ("set","refined"):
            p.error("The slot control is not permutation equivariant")
        net.test(("trio","long","tie","aliases","five","blank") if a.seed==101 else ("trio","long"))
        return
    if not a.out or a.out.exists():
        p.error("Provide a new --out filename")
    if a.task in ("resume","exchange"):
        if not a.input: p.error("Use --input with a saved physical state")
        with np.load(a.input,allow_pickle=False) as r:
            data=net.restore(dict(r),a.task=="exchange")
    else:
        sample=net.sample(a.input or BASE/"inputs"/(a.sample+".npz"))
        data=net.predict(sample,a.task=="save")
    with a.out.open("xb") as f:
        np.savez_compressed(f,**data)
    print("SAVED",a.task,a.method,a.out.name)


if __name__=="__main__":
    main()
