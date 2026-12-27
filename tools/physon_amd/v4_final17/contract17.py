"""CPU-only streaming interface contract checks on the released, non-test demonstration."""
from pathlib import Path
import sys
import hashlib
import json
import zipfile
from tempfile import TemporaryDirectory
import numpy as np
import torch


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("The adapter accepted an invalid payload")


def run(home):
    sys.path.insert(0,str(home))
    from confirm17 import Confirmation,load,image,PULSES,DATES
    api=Confirmation(device="cpu")
    trial=home/"trial"
    d=load(trial/"public.npz")
    rejected(lambda:api.assay(dict(d,first=np.array([9]))))
    rejected(lambda:api.assay(dict(d,shell=np.maximum(0,d["shell"]))))
    rejected(lambda:api.stream(d,"trust"))
    frames=[image(trial/"survey",t) for t in PULSES]
    for enhanced in (False,True):
        survey=api.assay(d,enhanced)
        rejected(survey.finish)
        rejected(lambda:survey.frame(PULSES[1],*frames[1]))
        for t,(rgb,depth) in zip(PULSES,frames):
            survey.frame(t,np.zeros_like(rgb),np.zeros_like(depth))
        blank=survey.finish()
        rejected(survey.finish)
        prior=(api.revision if enhanced else api.meta)["prior"]
        for key,label in (("material","mean"),("sd","sd"),("prob","missing")):
            np.testing.assert_array_equal(blank[key][0],np.asarray(prior[label],dtype=np.float32))
    z=api.infer(d,trial/"survey")
    initial={k:v.copy() for k,v in z.items()}
    rejected(lambda:api.stream(d,"trust",dict(z,edges=z["edges"][::-1])))
    rejected(lambda:api.stream(d,"trust",dict(z,absent=z["absent"].astype("int32"))))
    quiet=api.stream(d,"trust",z)
    flex=api.stream(d,"trust",z)
    records={}
    for j,t in enumerate(DATES):
        for label,view in (("quiet",quiet),("flex",flex)):
            rgb,depth=image(trial/label,t)
            if j==0:
                rejected(lambda:view.frame(t+12,rgb,depth))
                rejected(lambda:view.frame(t,rgb,depth.astype(np.float32)))
            q=view.frame(t,rgb,depth)
            rejected(lambda:view.frame(t,rgb,depth))
            assert ("active" in q)==(t>=44)
            if t==44:
                records[label]=q
            if t>=44:
                assert bool(q["active"][0])==(label=="flex")
                np.testing.assert_array_equal(q["prob"],records[label]["prob"])
            if t<=32:
                if label=="quiet":
                    first=q
                else:
                    for k in first:
                        np.testing.assert_array_equal(first[k],q[k])
            if label=="quiet":
                assert not q["local"].any()
    reference=api.roll(d,None,estimate=z)
    still=quiet.finish()
    active=flex.finish()
    rejected(quiet.finish)
    rejected(lambda:flex.frame(96,rgb,depth))
    for k in ("x","v","first","contact","impulse"):
        np.testing.assert_array_equal(reference[k],still[k])
    assert not active["violations"].any() and not still["violations"].any()
    assert not active["local"][:,:3].any() and active["local"][:,3:].any()
    assert abs(active["local"][:,:,:150].mean(2)).max()<2.e-6 and not active["local"][:,:,150:].any()
    assert not np.array_equal(reference["x"][:,-1],active["x"][:,-1])
    for k in initial:
        np.testing.assert_array_equal(initial[k],z[k])
    p,seq=api.parent.old.stream.read_stream(home/"base/prior/sample/observed.npz")
    rejected(lambda:api.bonds(p,list(reversed(seq)),"recheck"))
    y=api.bonds(p,seq,"recheck",False)
    altered=[dict(item,known=np.ones_like(item["known"]),broken=np.ones_like(item["broken"])) for item in seq]
    other=api.bonds(p,altered,"recheck",False)
    for k in ("x","first","post_force","post_loss","budget"):
        np.testing.assert_array_equal(y[k],other[k])
    assert not y["violations"].any() and (y["budget"][...,0]-y["budget"][...,2]).max()<=.001
    assert (y["post_force"]*(y["first"][:,None]<=np.arange(192,256)[None,:,None])).max()==0.
    print("PASS isolated CPU contracts: input validation, chronology, blank fallback, gate commitment,",
          "frozen prior, post-break force and X without link leakage")


if __name__=="__main__":
    assert __debug__ and sys.flags.isolated and not torch.cuda.is_available()
    torch.set_num_threads(2)
    pkg=Path(__file__).resolve().parents[3]/"results/amd_v04_final17/package.json"
    meta=json.loads(pkg.read_text(encoding="utf8"))
    f=Path(sys.argv[1])/meta["name"]
    assert hashlib.sha256(f.read_bytes()).hexdigest()==meta["sha"]
    with TemporaryDirectory() as tmp:
        base=Path(tmp).resolve()
        home=base/"physon-confirm"
        with zipfile.ZipFile(f) as z:
            assert all((base/k).resolve().is_relative_to(home) for k in z.namelist())
            z.extractall(base)
        run(home)
