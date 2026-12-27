"""Explicit matched image baseline using directional agreement in two successive modal estimates."""
import torch
import numpy as np
from monitor18 import decisions
from volume13 import DATES

LEVELS=(.001,.002,.003,.004,.005,.006,.007,.008,.009,.010,.012,.014,.016,.018,.020,.022,.025,.028,.032,.040)


def coherent(z,threshold):
    modal=z[...,9:12]/30.
    prev=torch.cat((torch.zeros_like(modal[:,:1]),modal[:,:-1]),1)
    scale=(prev*modal).sum(-1).mean(-1).clamp_min(0.).sqrt()
    valid=(z[...,18]>0.).sum(2)>=6
    fire=(scale>=threshold)&valid
    enable=fire.int().cummax(1).values.bool()&valid
    clock=z.new_tensor(DATES[:z.size(1)])[None]
    return enable,torch.where(fire,clock,200.).amin(1),scale,scale


def prefix_call(gate,z,policy,method):
    if method=="coherent":
        return coherent(z,policy["coherent"])
    return decisions(z,gate(z),policy,method)


@torch.no_grad()
def score(index):
    from optics20 import gate_trials,clocks
    from families20 import design
    assert 0<=index<12
    out=[]
    for seed,a,base,est,feats,logits,packets,d in gate_trials("cal",index):
        time,dates,ix,deadline=clocks(d)
        rates=[]
        for value in LEVELS:
            first={k:coherent(z,value)[1] for k,z in feats.items()}
            t=first["kick"]
            fpr=(first["still"]<200).float().mean()
            early=(t<=time).float().mean()
            late=((t>time)&(t<=deadline)).float().mean()
            immediate=((t>time)&(t<=dates[ix])).float().mean()
            rates.append(torch.stack((fpr,early,late,immediate)))
        out.append(dict(seed=seed,values=torch.stack(rates).cpu().tolist()))
    return dict(source="cal",quality=design("A","cal",index)[1],rows=out,work_units=128)


def choose():
    from gate32 import R,read,persist,success
    success("agreement",12)
    data=[read(R/f"agreement/devA_{i}.json")["result"] for i in range(12)]
    x=np.array([np.mean([r["values"] for d in data if d["quality"]==k for r in d["rows"]],0)
               for k in ("clean","noise","novel","both")])
    bad=x[...,0].max(0)
    risk=x[...,1].max(0)
    cost=10.*np.maximum(0,bad-.045)+3.*np.maximum(0,risk-.05)+.8*bad+.25*risk+1.-x[...,2].mean(0)+.1*(1.-x[...,3].mean(0))
    level=LEVELS[int(cost.argmin())]
    persist("agreement",dict(source="cal",threshold=level,levels=LEVELS,values=x.tolist(),cost=cost.tolist()))
    print("CORRELATION",level,x[:,cost.argmin(),:].tolist())


if __name__=="__main__":
    choose()
