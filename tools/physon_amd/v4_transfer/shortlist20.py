"""Independent second development split. None of these geometries has a cut."""
from gate32 import R,read,persist,success,digest
from parents20 import C,solid,timed
from learn20 import load
from families20 import family,design,geometry,probe_images
from grid19 import observe
from interior19 import estimate
from consistency20 import supplemental
from actions19 import action
from mechanics20 import run_volume
from routes20 import delayed
from reductions20 import volume
from rank20 import assignment,candidates,rank,FAMILIES
from pathlib import Path
import sys
import torch


def propose():
    for phase in ("gridv","focusv","reserve","timely","residual"):
        success(phase,8)
    sets={name:read(R/(name+".json")) for name in FAMILIES.values()}
    cells=candidates(sets)
    hashes={k:digest(R/(k+".json")) for k in sets}
    persist("shortlist",dict(source="vcal",cells=cells,hashes=hashes,selection=digest(Path(__file__).parent/"rank20.py")))
    print("SHORTLIST",len(cells),cells,flush=True)


def evaluate(index):
    j,seed=assignment(index)
    opt=read(R/"optics.json")
    code,_=design("V","vcal",j)
    m,rig,_=geometry(code)
    d=family(m,"V","vcal",j)
    p=d["prior"]
    net=solid(seed)
    hazard=load("V",seed)
    frames=probe_images(rig,d,"V","vcal",j)
    x=observe(m,rig,p,net,frames,True)
    est=estimate(m,load("B",seed),x,p,opt["prior"],opt["decode"])
    est["uncertain"]=supplemental(m,p,net,x,est,load("E",seed))
    frozen={k:t.clone() for k,t in est.items()}
    truth=action(m,p,dict(material=d["field"],absent=d["gap"]),None,"strike")
    base=run_volume(m,p,est,net,"strike")
    v,cols,_=volume(m,base,truth)
    del base
    rows=[]
    candidates=read(R/"shortlist.json")["cells"]
    for mode,i,params in candidates:
        out,cost=timed(lambda:delayed(mode,m,p,est,net,"strike",hazard,params),64)
        values,names,_=volume(m,out,truth)
        assert names==cols
        assert all(torch.equal(t,est[k]) for k,t in frozen.items())
        rows.append(dict(arm=mode,number=i,values=values.tolist(),cost=cost))
        del out
    return dict(source="vcal",columns=cols,j=j,geometry=code,seed=seed,choices=rows,baseline=v.tolist(),
                shortlist=digest(R/"shortlist.json"),work_units=(1+len(candidates))*64)


def choose():
    success("shortlist",32)
    choices=read(R/"shortlist.json")["cells"]
    data=[read(R/f"shortlist/profileE_{j}.json")["result"] for j in range(32)]
    assert all(x["source"]=="vcal" and x["shortlist"]==digest(R/"shortlist.json") for x in data)
    rows,winner=rank(data,choices)
    persist("finalv",dict(source="vcal",ranked=rows,winner=winner["index"],settings=winner["policy"]))
    print("FINALV",winner,flush=True)


if __name__=="__main__":
    {"propose":propose,"choose":choose}[sys.argv[1]]()
