"""Frozen goal trials. Programs operate on public features, grade() alone handles reference payoffs."""
import torch
import numpy as np
from rank import GOALS,G,goal_vectors,objective,tokens,trained
from planner import get
from trial import SEEDS,RECORD,S,read,digest,save_rows,locked,lock,now
from analysis_shared import details
from fast import fingerprints

PANELS=dict(test=256,place=64,width=64,low=64)
BASE=("random","fixed","elastic","ft2","blind")
METHODS=BASE+("a2","rank")


def hashes():
    files={k:v for r in details(RECORD,"a-fit") for k,v in r["weights"].items()}
    assert len(files)==16 and all(digest(S/"models"/k)==v for k,v in files.items())
    return files


@torch.no_grad()
def choose(book,seed,files):
    assert set(book)=={"ft2","a2","elastic","context"}
    target=goal_vectors("cuda")
    scores={k:objective(book[k],target)[0] for k in ("ft2","elastic","a2")}
    for mode in ("rank","blind"):
        net=trained(seed,mode,files)
        scores[mode]=net(*tokens(book,mode)).view(-1,G,4)
    assert all(torch.isfinite(x).all() for x in scores.values())
    return scores


def score(split,n,seed,files,fixed=None):
    book=get(split,n,seed)
    ref=book.pop("ref")
    scores=choose(book,seed,files)
    total,track,fail=objective(ref,goal_vectors("cuda"))
    low=total.amin(2)
    if fixed is None:
        assert split=="cal"
        fixed=total.reshape(n,2,G,4).mean(0).argmin(2).tolist()
    picks={k:v.argmin(2) for k,v in scores.items()}
    picks["fixed"]=torch.tensor(fixed,device="cuda").repeat(n,1)
    picks["random"]=None
    best=total.amin(2)
    near=ref.new_tensor([s[1] for s in GOALS]).long()
    delta=ref[:,None,:,2:4].expand(-1,G,-1,-1).gather(-1,near[None,:,None,None].expand(len(ref),-1,4,1)).squeeze(3)
    viable=track.amin(2)<=.25
    metrics={}
    for arm,code in picks.items():
        def take(x):return x.mean(-1) if code is None else x.gather(2,code[...,None]).squeeze(2)
        actual=take(total)
        hit=take((total==best[...,None]).float())
        values=dict(regret=actual-best,total=actual,hit=hit,track=take(track),collateral=take(fail),
                    achieved=take((track<=.25).float()),unreachable=(~viable).float(),best=best,
                    pulse_response=take(delta),avoidable=total.amax(2)-low)
        for label,mask in (("left",[g[1]==0 for g in GOALS]),("right",[g[1]==1 for g in GOALS]),
                           ("care",[g[3]>.1 for g in GOALS]),("same",[g[1]==g[0] for g in GOALS])):
            values[label]=(actual-best)[:,torch.tensor(mask,device="cuda")].mean(1)
        metrics[arm]={k:x.mean(1) if x.ndim==2 else x for k,x in values.items()}
    return metrics,picks,scores,ref,fixed


@torch.no_grad()
def run(seed,cal=False):
    t=now()
    if cal:
        cfg={}; files=hashes();panels={"cal":128}
    else:
        cfg=locked();files=read(RECORD/"lock.json")["weights"]
        assert cfg["accelerator"]==fingerprints()
        panels=PANELS
    out=[];meta={}
    for split,n in panels.items():
        metrics,picks,scores,ref,fixed=score(split,n,seed,files,cfg.get("fixed"))
        for arm,m in metrics.items():
            data=torch.stack(list(m.values()),1).cpu().tolist()
            codes=picks[arm].tolist() if arm!="random" else [""]*(n*2)
            for i,d in enumerate(data):
                out.append(dict(case=i//2,seed=seed,origin=[19,32][i%2],split=split,arm=arm,
                                order="".join(map(str,codes[i])),**dict(zip(m,d))))
        if cal:
            meta=dict(fixed=fixed,means={k:float(m["regret"].mean()) for k,m in metrics.items()})
        elif split=="test" and seed==101:
            meta=dict(sample=dict(case=0,goals=GOALS,actual=ref[:2].tolist(),forecasts={k:v[:2].tolist() for k,v in scores.items()}))
    return dict(**save_rows(("cal" if cal else "confirm")+str(seed),out),**meta,work_units=sum(panels.values())*2*G*len(METHODS),wall_s=now()-t)


def freeze():
    for phase in ("a-bench","a-parity","a-prepare","a-speed","a-fit","a-cal"):
        part=list(details(RECORD,phase))
        if phase=="a-parity":assert all(x["parity"] for x in part)
    assert len(part)==8 and all(row["fixed"]==part[0]["fixed"] for row in part)
    table={arm:float(np.mean([row["means"][arm] for row in part])) for arm in METHODS}
    candidate=min(("a2","rank"),key=table.get)
    control=min(BASE,key=table.get)
    cfg=dict(candidate=candidate,control=control,calibration=table,goals=GOALS,fixed=part[0]["fixed"],rng=61131971,
             bootstrap=50000,panels=PANELS,accelerator=fingerprints(),methods=METHODS)
    print(candidate,control,table)
    print("SEAL",lock(hashes(),cfg))


if __name__=="__main__":freeze()
