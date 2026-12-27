"""Calibrated strength probability and causal live-structure score."""
import torch,numpy as np
from trial import SEEDS,RECORD,S,W,save_rows,now,digest,read,lock,locked,source,utc,dump
from analysis_shared import details
from evidence import prob,analytic
from learn import network,files,load,CAL
from world import runtime,frozen,encode,packed,state_bytes,decode,unpacked,equal,restore
from apparatus import specimen_group
from prepare import hidden

PANELS={"test":256,"both":256,"width":128,"notch":128,"noise":128,"low":64,"blank":64,"twins":64,"paired":128}
TEMPS=(.5,.7,.85,1.,1.25,1.5,2.,3.)
SCALE=(0.,.5,1.,1.5,2.,3.,4.,6.,8.,12.)
ARMS=("posterior","explicit","constant","permuted","hard")


def prediction(net,data,temp,scale):
    public={k:data[k] for k in ("h","context")}
    assert set(public)=={"h","context"}
    p=prob(net,public,temp)
    x=analytic(public,scale)
    blind=torch.full_like(p,.5)
    # Permute across families, keeping sibling correspondence.
    return dict(posterior=p,explicit=x,constant=blind,permuted=p.roll(2),hard=(p>.5).float())


def outputs(p,q):
    correct=q["label"]
    a,b,c,d=q["moves"].T
    # Squared score of the probability of current support. The last term recovers the mixture cross term.
    structural=(p*b+(1-p)*d-p*(1.-p)*q["contrast"]).clamp_min(0.)
    risky=torch.maximum(p,1.-p)>=.90
    hit=(p>.5)==(correct>.5)
    assigned=torch.where(correct>.5,p,1.-p)
    return dict(brier=(p-correct).square(),nll=-assigned.clamp_min(1.e-6).log(),confidence=torch.maximum(p,1.-p),
                accuracy=torch.where(p==.5,.5,hit.float()),coverage=(assigned>=.1).float(),
                sharp=risky.float(),confident_wrong=(risky&~hit).float(),support=structural,expected_position=p*a+(1-p)*c,
                p=p,broken=q["damage"],difference=q["contrast"],visibility=q["context"][:,2],
                material=q["charge"],gaps=q["connection"],visible_initial=q["context"][:,7])


@torch.no_grad()
def calibrate(seed):
    t=now()
    net=network(seed,files())
    z=load("cal",CAL,seed)
    tests={}
    for label,grid in (("posterior",TEMPS),("explicit",SCALE)):
        result=[]
        for value in grid:
            p=prediction(net,z,value if label=="posterior" else 1.,value)[label]
            result.append(float((p-z["label"]).square().mean()))
        tests[label]=result
    omitted={k:torch.zeros_like(z[k]) for k in ("context","h")}
    assert torch.equal(prob(net,omitted,1.),torch.full_like(z["label"],.5))
    return dict(risk=tests,prior=.25,verified=True,work_units=CAL*2*(len(TEMPS)+len(SCALE)),wall_s=now()-t)


def choice():
    rows=list(details(RECORD,"c-cal"))
    assert len(rows)==8
    summary={k:np.mean([v["risk"][k] for v in rows],0).tolist() for k in rows[0]["risk"]}
    return dict(temperature=TEMPS[int(np.argmin(summary["posterior"]))],scale=SCALE[int(np.argmin(summary["explicit"]))],
                risk=summary)


@torch.no_grad()
def sample(seed):
    t=now();cfg=choice()
    api=runtime(seed)
    opened,active,_=specimen_group(api,"check",0,4)
    p=opened[3];m=opened[0]
    public,(field,x,low,high)=hidden(api,opened,active)
    base=encode(api,m,p,field,x)
    assert decode(api,unpacked(packed(base)))[0].e==m.e
    net=network(seed,files())
    out=prob(net,public,cfg["temperature"])
    # No realized internal field, future action, reference motion or target enters the portable state.
    vals=dict(initial=np.frombuffer(packed(base),dtype=np.uint8),height=active[3].cpu().numpy(),
              weak=np.frombuffer(state_bytes(low),dtype=np.uint8),strong=np.frombuffer(state_bytes(high),dtype=np.uint8),
              h=public["h"].cpu().numpy(),context=public["context"].cpu().numpy(),posterior=out.cpu().numpy())
    f=S/"stats"/"world44.npz"
    with f.open("xb") as dst:np.savez_compressed(dst,**vals)
    return dict(root=str(base["digest"]),name=f.name,sha=digest(f),seed=seed,n=8,bytes=f.stat().st_size,
                work_units=8,wall_s=now()-t)


@torch.no_grad()
def confirm(seed):
    t=now();cfg=locked()
    net=network(seed,read(RECORD/"lock.json")["weights"])
    rows=[];demo={}
    for split,n in PANELS.items():
        z=load(split,n,seed)
        pred=prediction(net,z,cfg["temperature"],cfg["scale"])
        if split=="blank":
            assert not z["context"][:,2].any() and not z["context"][:,7].any()
            assert (pred["posterior"]==.5).all()
        if split in ("twins","paired"):
            assert torch.equal(z["label"][::2],1.-z["label"][1::2])
            if split=="twins":
                assert torch.equal(z["h"][::2],z["h"][1::2])
                assert torch.equal(pred["posterior"][::2],pred["posterior"][1::2])
        for name,p in pred.items():
            v=outputs(p,z)
            if seed==101 and name=="posterior":
                demo[split]=dict(probability=p[:24].tolist(),reference=z["label"][:24].tolist(),
                                 amplitude=z["context"][:24,8].tolist(),fraction=v["difference"][:24].tolist())
            for i,values in enumerate(torch.stack(list(v.values()),1).cpu().tolist()):
                rows.append(dict(case=i//2,variant=i%2,seed=seed,arm=name,split=split,label=int(round(z["label"][i].item())),
                                 **dict(zip(v,values))))
    return dict(**save_rows("confirm_"+str(seed),rows),work_units=sum(PANELS.values())*2*len(ARMS),
                wall_s=now()-t,demo=demo,verified=True)


def freeze():
    for phase in ("bench","probe","prepare","speed","fit","cal","sample"):
        r=list(details(RECORD,"c-"+phase))
    cfg=choice()
    release=read(RECORD/"release.json")
    assert r[0]["sha"]==release["example"]==digest(S/"stats/world44.npz")
    assert files()==release["weights"] and release["calibration"]==cfg
    cfg.update(models=ARMS,panels=PANELS,bootstrap=50000,rng=97251311,receipt=digest(RECORD/"release.json"))
    print(cfg["temperature"],cfg["scale"],cfg["risk"])
    print("SEAL",lock(files(),cfg))


if __name__=="__main__":freeze()
