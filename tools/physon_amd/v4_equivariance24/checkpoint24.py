"""Portable causal continuation. Material reindexing changes only typed coordinates of the belief."""
from pathlib import Path
import numpy as np
import torch
from world24 import relabel,move_mass,restore,validate,PUBLIC,T,END,DYNAMIC
from env24 import numpy,save
from transfer20 import checksum
from memory22 import model_hash

SCHEMA="ft24-state-1"


def encode(app,m,p,z,s):
    validate(m,p)
    d=dict(format=np.array(SCHEMA),time=np.array(T),shape=np.array(m.shape),seed=np.array(app.seed),
           physics=np.array(model_hash(app.physics)),a=numpy(m.a),b=numpy(m.b),ids=numpy(m.keep))
    for prefix,keys,v in (("p",PUBLIC,p),("z",("prob","gaps","absent"),z),("s",DYNAMIC,s)):
        for k in keys:
            d[prefix+"_"+k]=numpy(v[k])
    d["digest"]=np.array(checksum(d))
    return d


def verified(app,record):
    if str(record["digest"])!=checksum(record) or str(record["format"])!=SCHEMA or int(record["time"])!=80:
        raise ValueError("Invalid state digest or version")
    if int(record["seed"])!=app.seed or str(record["physics"])!=model_hash(app.physics):
        raise ValueError("Mismatched forward model")
    m=app.app.primary.domain(tuple(record["shape"]))[0]
    if not all(np.array_equal(numpy(v),record[k]) for k,v in (("ids",m.keep),("a",m.a),("b",m.b))):
        raise ValueError("Mismatched geometry")
    def read(label,columns):
        return {k:torch.as_tensor(record[label+"_"+k],device=m.device) for k in columns}
    p=read("p",PUBLIC)
    z=read("z",("prob","gaps","absent"))
    s=read("s",DYNAMIC)
    if len(record)!=9+len(PUBLIC)+3+len(DYNAMIC):
        raise ValueError("Extra fields")
    validate(m,p)
    if z["gaps"].shape!=(len(p["x"]),len(m.edges)) or not ((z["gaps"]>=0)&(z["gaps"]<=1)).all():
        raise ValueError("Corrupt prior")
    if ((s["first"]<0)|(s["first"]!=s["first"].floor())).any() or s["fault"].any() or s["res"].max()>2.e-5:
        raise ValueError("Invalid historical state")
    return m,p,z,s


def exchange(app,record,perm):
    m,p,z,s=verified(app,record)
    q=relabel(p,perm)
    return encode(app,m,q,dict(z,prob=move_mass(z["prob"],perm)),s)


def resume(app,record):
    m,p,z,s=verified(app,record)
    return restore(m,p,app.physics,z,s)
