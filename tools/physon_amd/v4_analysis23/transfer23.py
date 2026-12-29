"""Material-aware FT19R inference and FT22 continuation with explicit external category mapping."""
from pathlib import Path
import sys,os,argparse,hashlib,json
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from portable23 import Session
MODES=("original","forward","both","canonical")


def order(public):
    """Convert only the inverse stage to low-to-high hardness. Never mutate a public input."""
    import torch
    flip=public["materials"][:,0,0]>public["materials"][:,1,0]
    shell=public["shell"]
    mat=torch.where(flip[:,None,None],public["materials"].flip(1),public["materials"])
    labels=torch.where(flip[:,None]&(shell>=0),1-shell,shell)
    return dict(public,materials=mat,shell=labels),flip


class Version:
    """Read-only binding of the selected forward Transformer to the pinned snapshot interface."""
    class Dynamics:
        def __init__(self,volume):
            self.volume=volume

        def network(self,stage):
            if stage!=10:
                raise ValueError("This state requires the FT10 volume architecture")
            return self.volume

    def __init__(self,app,volume):
        from types import SimpleNamespace
        self.seed=app.seed
        self.primary=SimpleNamespace(domain=app.primary.domain,parent=SimpleNamespace(parent=self.Dynamics(volume)))


class Integrated(Session):
    def __init__(self,seed=101,device="cpu"):
        super().__init__(seed,device)
        from common import solid
        from materials_c import network
        self.original=solid(self.app)
        self.broad=network(self.app,"broad",self.locks["coverage"]["weights"])

    def public(self,path):
        from common import load
        from rig13 import ImageSet
        from probe16 import PULSE
        d=load(HERE/"inputs/material_order.npz" if path is None else path)
        names=("x","v","shell","mass","materials")
        allowed={*names,"shape",*[f"survey_{slot}_{k}" for slot in PULSE for k in ("rgb","z")]}
        if set(d)!=allowed:
            raise ValueError("Only the public state, geometry and four probe packets are accepted")
        m,rig,_=self.app.primary.domain(d["shape"])
        if m.shape!=(6,5,5):
            raise ValueError("This transfer was evaluated on 6 x 5 x 5 specimens")
        p=self.app.primary.public(m,{k:d[k] for k in names})
        survey=[ImageSet(t,*(self.torch.as_tensor(d[f"survey_{t}_{k}"],device=m.device) for k in ("rgb","z"))) for t in PULSE]
        return m,rig,p,survey

    def inference(self,m,rig,p,survey,mode):
        from grid19 import observe
        app=self.app
        if mode not in MODES:
            raise ValueError(mode)
        net=self.broad if mode in ("both","canonical") else self.original
        if mode=="canonical":
            q,flip=order(p)
        else:
            q=p
            flip=self.torch.zeros(len(p["x"]),dtype=self.torch.bool,device=m.device)
        u=app.primary
        signal=observe(m,rig,q,net,survey,False)
        old=u.reader.estimate(m,u.model("B"),signal,q,app.policy["prior"],app.policy["decode"])
        old["uncertain"]=u.aux.supplemental(m,q,net,signal,old,u.model("E"))
        new=app.material.correct(m,q,net,signal,old,app.model("B"),app.policy["field"])
        new["material"]=self.torch.where(flip[:,None],1.-new["material"],new["material"])
        return {k:new[k] for k in old},flip

    def encode(self,visible,mode):
        from memory22 import sequential,clone_state,encode
        m,rig,p,survey=visible
        z,flip=self.inference(m,rig,p,survey,mode)
        net=self.original if mode=="original" else self.broad
        w=sequential(m,p,z,net)
        return encode(m,p,z,clone_state(w),Version(self.app,net))

    def resume(self,data):
        from memory22 import model_hash,decode,suffix,drive
        if str(data["network"])==model_hash(self.broad):
            net=self.broad
        elif str(data["network"])==model_hash(self.original):
            net=self.original
        else:
            raise ValueError("Unknown network digest for this seed")
        m,p,_,w=decode(Version(self.app,net),data)
        y=suffix(m,w,drive(m,p))
        y.update(source=data["digest"],network=data["network"])
        return y

    def test(self):
        from memory22 import decode,model_hash
        from common import numpy
        with self.torch.no_grad():
            m,rig,p,views=visible=self.public(None)
            sorted_p,flip=order(p)
            assert flip.all()
            z,flipped=self.inference(*visible,"canonical")
            sorted_est,no_flip=self.inference(m,rig,sorted_p,views,"canonical")
            assert flipped.all() and not no_flip.any()
            assert self.torch.equal(z["absent"],sorted_est["absent"])
            assert self.torch.equal(z["prob"],sorted_est["prob"])
            assert self.torch.allclose(z["material"],1.-sorted_est["material"],atol=1.e-7)
            for mode in MODES:
                state=self.encode(visible,mode)
                assert np.array_equal(state["public_materials"],numpy(p["materials"]))
                assert np.array_equal(state["public_shell"],numpy(p["shell"]))
                target=self.original if mode=="original" else self.broad
                assert str(state["network"])==model_hash(target)
                y=self.resume(state)
                assert not y["violations"].any() and y["residual"].max()<=2.e-5
                if mode=="canonical":
                    altered={k:v.copy() for k,v in state.items()}
                    altered["network"]=np.array(model_hash(self.original))
                    try:
                        self.resume(altered)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("Corrupted network binding was accepted")
                print("PASS",self.app.seed,mode,str(state["digest"]),float(y["residual"].max()),flush=True)
            print("EXCHANGE_VERIFIED",self.app.seed,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--mode",choices=MODES,default="canonical")
    p.add_argument("--task",choices=("save","resume","run"),default="run")
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--test",action="store_true")
    a=p.parse_args()
    api=Integrated(a.seed,a.device)
    if a.test:
        api.test()
        return
    if not a.out or a.out.exists():
        p.error("Choose an unused --out location")
    from common import load,save
    with api.torch.no_grad():
        if a.task=="resume":
            if not a.input:
                p.error("Provide a saved state")
            data=api.resume(load(a.input))
        else:
            data=api.encode(api.public(a.input),a.mode)
            if a.task=="run":
                data=api.resume(data)
    save(a.out,data)
    print("SAVED",a.task,a.out.name)


if __name__=="__main__":
    main()
