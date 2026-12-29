"""Formal generation and evaluation. Acquire public packets once per family batch."""
import copy
import sys
import torch
import numpy as np
from setup26 import ROOT,SEEDS,watch,jsonwrite,boot,sha,claim
from seal26 import open_seal,work


def split_reference(ref):
    from memory22 import DYNAMIC
    w=copy.copy(ref)
    for key in DYNAMIC:
        setattr(w,key,getattr(ref,key).clone())
    w.frames=dict(ref.frames)
    w.trace=list(ref.trace)
    w.events=list(ref.events)
    return w


def pulse_reference(m,p,ref):
    from memory22 import jump,drive
    ref.advance(112)
    jump(ref,drive(m,p)[112])
    return ref.finish()


def same_prefix(a,b,cut):
    assert torch.equal(a["x"][:,:cut],b["x"][:,:cut])
    assert torch.equal(a["v"][:,:cut-1],b["v"][:,:cut-1])
    assert torch.equal(a["first"].clamp_max(113),b["first"].clamp_max(113))


def evaluate(app,shown,nets,settings,targets,hidden):
    from bank26 import forecast,probabilities
    from scores26 import proceed,score
    m,p=shown[4],shown[6]
    model=forecast(app,shown,nets,settings["inverse"])
    alternative=probabilities(model["costs"],model["mass"],settings["decision"])
    frozen=[{k:{field:value.clone() for field,value in s[k].items()} for k in ("state","ctrl","z")}
            for s in model["bank"]]
    results={}
    audits=[]
    free=None
    for action,ref in targets.items():
        outputs,report=proceed(app,m,p,model,action)
        if action=="free":
            free=outputs
        else:
            for a,b in zip(free,outputs):
                same_prefix(a,b,9)
        d=score(m,outputs,ref,hidden,model)
        d["sharp"]=alternative.cpu().numpy()
        results[action]=d
        audits.append(report)
    for saved,actual in zip(frozen,model["bank"]):
        for name,fields in saved.items():
            assert all(torch.equal(value,actual[name][field]) for field,value in fields.items())
    return results,audits


def store(stage,panel,start,rows,info,digest):
    from common import save
    name=f"{stage}_{panel}_{start:04d}"
    folder=ROOT/"scores"
    path=folder/(name+".npz")
    arrays={k:np.stack([d[k] for d in rows]) for k in rows[0]}
    assert len(rows)==8 and all(np.isfinite(a).all() for a in arrays.values())
    if panel=="blank":
        assert (arrays["mass"]==0).all() and (arrays["weights"][...,0]==1).all()
        assert (arrays["sharp"][...,0]==1).all()
    save(path,arrays)
    receipt=dict(name=name,lock=digest,sha=sha(path),seeds=list(SEEDS),families=arrays["mass"].shape[1]//2,
                 audit=info,immutable=True,paired_action=stage=="repeat")
    jsonwrite(path.with_suffix(".json"),receipt)
    print("COMPLETE",name,receipt["sha"],flush=True)


@torch.no_grad()
def main():
    digest=sys.argv[1]
    with watch("seal"):
        policy=open_seal(digest)
    with watch("load"):
        apps=boot(seeds=SEEDS)
        from bank26 import modules
        from acquire26 import measure,swap_images
        models={s:modules(apps[s],True,policy["weights"]) for s in SEEDS}
    for stage,panel,start,n in claim("formal",[("_".join(map(str,w[:3])),w) for w in work()]):
        key=f"{stage}_{panel}_{start:04d}"
        with watch("acquire",n*2,task=key):
            shown,ref,hidden=measure(apps[101],stage,panel,start,n)
            g,p=shown[4],shown[6]
            alternate=split_reference(ref) if stage=="repeat" else None
            targets={"free":ref.finish()}
            if alternate is not None:
                targets["pulse"]=pulse_reference(g,p,alternate)
                same_prefix(targets["free"],targets["pulse"],29)
                assert not torch.equal(targets["free"]["v"][:,28],targets["pulse"]["v"][:,28])
        records={}
        info={}
        variants={"matched":shown}
        if panel=="swap":
            variants["swapped"]=swap_images(shown)
        for seed in SEEDS:
            for variant,packets in variants.items():
                with watch("forecast",n*2,task=key,batch=n*2,seed=seed,variant=variant,
                           actions=len(targets),branches=5):
                    scores,audits=evaluate(apps[seed],packets,models[seed],policy,targets,hidden)
                for (action,d),report in zip(scores.items(),audits):
                    label=panel if variant=="matched" else "wrong"
                    if action=="pulse":
                        label="pulse"
                    records.setdefault(label,[]).append(d)
                    info.setdefault(label,[]).append(dict(seed=seed,ref=float(targets[action]["residual"].max()),**report))
        with watch("save",n*2*8*len(records),task=key):
            for label,rows in records.items():
                store(stage,label,start,rows,info[label],digest)
        del variants,shown,targets,ref,hidden,records


if __name__=="__main__":
    main()
