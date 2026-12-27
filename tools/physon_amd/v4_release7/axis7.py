"""Measure rounding of the public action matrix without reading forecast outcomes."""
from build7 import A,KA,B,KB,C,KC,D,KD,W,Path,read,save,sha
import torch


def scan(mesh,path,records):
    total=diff=half=0
    maximum=0.
    for key,meta in records.items():
        p=path/key
        assert sha(p)==meta["sha"]
        d=torch.load(p,weights_only=True,mmap=True,map_location="cpu")
        mat=d["A"]
        axis=d["axis"]
        recomputed=torch.einsum("nj,bkj->bnk",mesh.ref,mat)
        rounded=torch.einsum("nj,bkj->bnk",mesh.ref,mat.half().float())
        delta=(recomputed-axis).abs().amax((1,2))
        total+=len(axis)
        maximum=max(maximum,float(delta.max()))
        diff+=int((delta>0).sum())
        half+=int((rounded==axis).all(2).all(1).sum())
    return dict(n=total,changed=diff,maximum=maximum,match_after_rounding=half)


def main():
    from core32 import Mesh
    torch.set_num_threads(2)
    mesh=Mesh("cpu")
    results={}
    for phase,w,s in (("FT7",A,KA),("FT7B",B,KB),("FT7C",C,KC),("FT7D",D,KD)):
        results[phase]=scan(mesh,s/"data",read(w/"records/panel.json")["files"])
    z=read(A/"records/prepared.json")["files"]
    for phase in ("fit","dev","cal"):
        results[phase]=scan(mesh,KA/"work",{k:v for k,v in z.items() if k.startswith(phase+"_")})
    print(results,flush=True)
    save(W/"records/axis.json",dict(tally=results,code=sha(Path(__file__))))


if __name__=="__main__":
    main()
