"""Assemble a local browser lab from the non-scoring, fully re-inferred permutation sweeps."""
from pathlib import Path
import argparse,base64,hashlib,itertools,json
import numpy as np

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE.parents[3]/"results/amd_v04_equivariance24"
MODES=("tie","trio","long","quad","base","cross")


def encode(arr,dtype):
    return base64.b64encode(np.ascontiguousarray(arr,dtype=dtype).tobytes()).decode("ascii")


def data(file):
    with np.load(file,allow_pickle=False) as d:
        z=dict(d)
    b=int(z["bound"])
    n=len(z["ref"])
    k=len(z["table"])
    orders=z["orders"].tolist()
    assert orders==[list(r) for r in itertools.permutations(range(k))]
    assert np.array_equal(np.flatnonzero(z["internal"]),z["core"])
    assert (z["shell"][z["core"]]==-1).all()
    arms=[k[:-2] for k in z if k.endswith("_x")]
    initial=z["ref_x"][0,0]
    rot=initial[[25,5,1]]-initial[0]
    centroid=initial[:b].mean(0)
    assert np.allclose((initial[:b]-centroid)@rot.T,z["ref"][:b],atol=3.e-6)
    a,c=z["a"],z["b"]
    link=np.abs(initial[a]-initial[c])
    axial=np.linalg.norm(link,axis=-1)<1.05
    meta={k:z[k].tolist() for k in ("table","core","shell","orders","a")}
    meta.update(b=b,ends=c.tolist(),n=n,rotation=rot.tolist(),center=centroid.tolist(),wire=np.flatnonzero(axial).tolist(),
                sha=hashlib.sha256(file.read_bytes()).hexdigest())
    cases=[]
    for twin in range(2):
        group={}
        for arm in arms:
            x=z[arm+"_x"][twin]
            event=z[arm+"_first"][twin]
            prob=z[arm+"_prob"][twin]
            if arm=="ref":
                x,event,prob=x[None],event[None],prob[None]
            elif arm in ("set","refined"):
                assert all(np.array_equal(v,np.broadcast_to(v[:1],v.shape)) for v in (x,event,prob,z[arm+"_gap"][twin]))
                x,event,prob=x[:1],event[:1],prob[:1]
            assert x.shape==(len(prob),41,n,3) and event.shape==(len(prob),len(a))
            assert np.max(abs(prob.sum(-1)-1))<2.e-6
            assert np.isfinite(x).all() and np.all((event>=0)&(event<=161)&(event==np.round(event)))
            metrics=[]
            for i in range(len(prob)):
                delta=np.abs(prob[i].astype(float)-prob[0])
                site,material=np.unravel_index(delta.argmax(),delta.shape)
                change=np.abs(x[i].astype(float)-x[0])
                target=c<b
                diff=event[i]!=event[0]
                error=np.linalg.norm(x[i,21:,:b].astype(float)-z["ref_x"][twin,21:,:b],axis=-1).mean()
                metrics.append(dict(site=int(site),color=int(material),delta=float(delta.max()),
                                    events=int(diff[target].sum()),motion=float(change.max()),error=float(error)))
            group[arm]=dict(x=encode(x,"<f4"),p=encode(prob,"<f4"),first=encode(event,"u1"),scores=metrics)
        cases.append(group)
    meta.update(samples=cases)
    return meta


def html(folder):
    from zipfile import ZipFile
    with ZipFile(folder/"FT24-evidence.zip") as z:
        manifest=json.loads(z.read("verified.json"))
    app={}
    for mode in MODES:
        path=folder/"samples"/f"tracks_{mode}.npz"
        app[mode]=data(path)
        assert app[mode]["sha"]==manifest["products/samples/"+path.name][1]
    def read(f): return json.loads((EVIDENCE/f).read_bytes())
    main,repeat,link,safe=map(read,("primary-summary.json","revision-summary.json","transfer/summary.json","precision/summary.json"))
    proof={}
    for k,q in main.items():
        gain=lambda r,v:[r["paired"][v][key] for key in ("value","lo","hi")]
        proof[k]=dict(n=q["families"],uniform=gain(q,"uniform_location"),mix=gain(q,"uniform_mix"))
        if k in ("base","cross","tie"):
            proof[k].update(old=gain(q,"sorted_location"),new=gain(repeat[k],"sorted_location"))
        if k in ("trio","long"):
            proof[k].update(vscontrol=gain(repeat[k],"control_location"),upgrade=gain(repeat[k],"set_location"),
                            transfer=gain(link[k],"RM_vs_SM_position"))
    total=sum(v["paired"] for v in safe.values())
    good=sum(v["comparisons"]["stable_perm"]["changed"] for v in safe.values())
    old=sum(v["comparisons"]["original_perm"]["above_envelope"] for v in safe.values())
    assert (total,good,old)==(10752,0,5)
    blob=json.dumps(dict(cases=app,proof=proof),separators=(",",":"),allow_nan=False)
    template=(HERE/"lab24.html").read_text(encoding="utf8")
    assert template.count("__OBSERVATIONS__")==1
    return template.replace("__OBSERVATIONS__",blob).encode()


def reproduce(folder,check):
    result=html(folder)
    path=folder/"FT24-lab.html"
    if check: assert result==path.read_bytes(),"Lab differs from the exported trajectories"
    else: path.write_bytes(result)
    print("FT24 offline laboratory",len(result),hashlib.sha256(result).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    reproduce(opt.folder,opt.check)
