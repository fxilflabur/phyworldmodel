"""Non-test estimates, thresholds and increments. Pure training-set priors."""
from statistics import mean
import sys
import torch
import numpy as np
from gate32 import W,S,R,read,digest,success,persist
from parents20 import C,components,solid,network,previous,ancestors
from families20 import geometry,family,design,frames,probe_images
from collect20 import receipt,TRAIN,DEV
from learn20 import load
from grid19 import observe
from interior19 import estimate,default
from monitor18 import predicted,decisions,Online,score_features
from volume13 import DATES
from fork17 import unique
from metrics17 import stat15,means
from policy17 import TEMP,THRESHOLD,choose16

TUNE=(101,102)
THRESHOLDS={
    "prob":(.20,.35,.45,.5,.58,.68,.75,.80,.85,.90,.925,.95,.97,.98,.99,.995,.998),
    "threshold":(.008,.010,.012,.014,.016,.018,.020,.022,.025,.030,.036,.044,.055),
    "change":(.004,.006,.008,.010,.012,.014,.016,.018,.020,.024,.030,.040)}
GAINS=((.95,.75),(.8,.60),(.80,.43),(.65,.38),(.95,.5),(1.,.8),(.70,.55),(.55,.29))
NGRIDS={"A":12,"B":16}


def empirical():
    n,count=torch.zeros(27,dtype=torch.float64),torch.zeros(27,dtype=torch.float64)
    all_f=[]
    for i in range(DEV["B"],DEV["B"]+TRAIN["B"]):
        info=receipt("B",i)
        f=S/"work"/info["name"]
        assert info["source"]=="fit" and digest(f)==info["sha"]
        d=C.pack(f)
        m,_,_=geometry(info["info"]["geometry"],"cpu")
        dx=(m.xyz[m.w]-m.xyz[m.u]).round().long()
        ix=(dx[:,0]+1)*9+(dx[:,1]+1)*3+(dx[:,2]+1)
        assert d["gap"].size(1)==len(ix)
        n.index_add_(0,ix,d["gap"].double().sum(0))
        count.index_add_(0,ix,torch.full_like(ix,len(d["gap"]),dtype=torch.float64))
        all_f.append(d["field"].double().flatten())
    values=torch.cat(all_f)
    return dict(mean=float(values.mean()),sd=float(values.std()),directions=(n/count.clamp_min(1)).tolist(),
                evidence=int(len(values)),edges=int(count.sum()))


def gate_trials(g,j):
    m,rig,_=geometry(0)
    d=family(m,"A",g,j)
    packets=frames(rig,d,g,j)
    images=probe_images(rig,d,"A",g,j)
    for seed in TUNE:
        model,opt=components(seed)
        _,est=unique(model,d["prior"],images,opt)
        base,feats=predicted(model["geom"],model["rig"],model["net"],d["prior"],est,packets)
        gate=load("A",seed)
        logits={k:gate(z) for k,z in feats.items()}
        model.update(local=network(15,seed,"node"),gate=gate)
        yield seed,model,base,est,feats,logits,packets,d


def clocks(d):
    t=d["shock"][:,0]
    dates=t.new_tensor(DATES)
    i=(t[:,None]>=dates).long().sum(1)
    deadline=dates[(i+1).clamp_max(len(DATES)-1)]
    return t,dates,i,deadline


def grid(part,index):
    assert 0<=index<NGRIDS[part]
    start=C.now()
    rows=[]
    if part=="A":
        for seed,a,base,est,feats,logits,packets,d in gate_trials("cal",index):
            time,dates,ix,deadline=clocks(d)
            cfg={}
            for name,levels in THRESHOLDS.items():
                rates=[]
                for value in levels:
                    policy={name:value}
                    select="learned" if name=="prob" else name
                    first={k:decisions(feats[k],logits[k],policy,select)[1] for k in feats}
                    t=first["kick"]
                    fpr=(first["still"]<200).float().mean()
                    early=(t<=time).float().mean()
                    late=((t>time)&(t<=deadline)).float().mean()
                    # Correctly attributed alarm before the second exposure carries extra weight.
                    immediate=((t>time)&(t<=dates[ix])).float().mean()
                    rates.append(torch.stack((fpr,early,late,immediate)))
                cfg[name]=torch.stack(rates).cpu().tolist()
            rows.append(dict(seed=seed,costs=cfg))
    else:
        code,_=design("B","cal",index)
        m,rig,_=geometry(code)
        d=family(m,"B","cal",index)
        p=d["prior"]
        images=probe_images(rig,d,"B","cal",index)
        for seed in TUNE:
            from interior19 import layout
            net=load("B",seed)
            x=observe(m,rig,p,solid(seed),images,True)
            geo={k:z[None].expand(64,*z.shape) for k,z in layout(m).items()}
            mu,sd,logit=net(x,p["shell"][:,m.faces].float(),p["materials"],geo)
            target=d["gap"]
            scores=[]
            f1=[]
            for temp in TEMP:
                u=(logit/temp).sigmoid()
                scores.append(float((u-target.float()).square().mean()))
                f1.append([float(2.*((u>=k)&target).sum()/((u>=k).sum()+target.sum()).clamp_min(1.)) for k in THRESHOLD])
            rows.append(dict(seed=seed,mse=float((mu-d["field"]).square().mean()),brier=scores,f1=f1))
    return dict(part=part,source="cal",index=index,geometry=design(part,"cal",index)[0],
                quality=design(part,"cal",index)[1],rows=rows,work_units=128,elapsed_s=C.now()-start)


def filter_settings(records):
    choices={}
    audits={}
    for key,levels in THRESHOLDS.items():
        cost=[]
        for style in ("clean","noise","novel","both"):
            costs=np.mean([v["costs"][key] for a in records if a["quality"]==style for v in a["rows"]],0)
            cost.append(costs)
        values=np.stack(cost)
        bad=values[...,0].max(0)
        risk=values[...,1].max(0)
        paths=values[...,2].mean(0)
        recall=values[...,3].mean(0)
        levels_cost=(10.*np.maximum(0,bad-.045)+3.*np.maximum(0,risk-.05)+.8*bad+.25*risk+
                     1.-paths+.10*(1.-recall))
        choices[key]=levels[int(levels_cost.argmin())]
        audits[key]=dict(levels=list(levels),values=values.tolist(),cost=levels_cost.tolist())
    return choices,audits


def choose():
    ancestors(True)
    for name,n in (("base",4),("initab",2),("cacheab",218),("pilotab",2),("fitab",16),("gridab",sum(NGRIDS.values()))):
        success(name,n)
    a,b=[[read(R/f"gridab/grid{part}_{i}.json")["result"] for i in range(n)] for part,n in NGRIDS.items()]
    assert all(z["source"]=="cal" for z in a+b)
    thresholds,curves=filter_settings(a)
    inverse,metric=choose16(b)
    prior=empirical()
    persist("optics",dict(gate=thresholds,decode=inverse,prior=prior,alarms=curves,links=metric,source="cal+fit"))
    print("OPTICS",thresholds,inverse,metric,prior["mean"],prior["sd"],flush=True)


def gain(index):
    assert 0<=index<16
    cfg=read(R/"optics.json")
    opt=dict(cfg["gate"],gain=GAINS[index//2])
    out=[]
    for j in (index%2,index%2+2):
        for seed,a,base,est,feat,logits,packets,d in gate_trials("cal",j):
            mode=decisions(feat["kick"],logits["kick"],opt,"learned")
            w=Online(a["geom"],a["rig"],a["net"],d["prior"],est,a["local"],a["gate"],opt,preset=mode)
            for f in packets["kick"]:
                w.frame(f)
            y=w.finish()
            z,n,_=stat15(a["m"],y,dict(truth=d["kick"]))
            out.append(dict(seed=seed,shard=j,**means(z,n)))
    return dict(source="cal",rows=out,setting=opt,work_units=len(out)*64)


def select_gain():
    success("selecta",16)
    scores=[]
    for i in range(8):
        both=[read(R/f"selecta/selectA_{j}.json")["result"] for j in (2*i,2*i+1)]
        rows=[v for a in both for v in a["rows"]]
        loss=mean(x["shape"]+.25*x["hidden"]+.20*x["pos"]+.05*x["vel"]+.003*x["j_err"] for x in rows)
        scores.append(loss)
    opt=read(R/"optics.json")["gate"]
    opt["gain"]=GAINS[int(np.argmin(scores))]
    persist("gatechoice",dict(source="cal",settings=opt,loss=scores,optics=digest(R/"optics.json")))
    print("GAIN",opt,scores,flush=True)


if __name__=="__main__":
    {"choose":choose,"gain":select_gain}[sys.argv[1]]()
