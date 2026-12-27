"""CPU paired statistics for FT7. No model, test loader or torch dependencies."""
import numpy as np

COLS=("pos","vel","window","window_vel","whole","pos4","pos8","tp","fp","fn","early_survivor",
      "all_tp","all_fp","all_fn","direct","inferred","physical","time_abs","time_signed",
      "kin_delta","kin_abs","kin_true","kin_pred","post48","v48","future_true","future_pred")
PACK=("seen","known","reported","direct","inferred","conflict","dx","dv","dk","abs_dk","updated",
      "pre","post","pre_vel","post_vel","k_abs","c_abs","k_sd","c_sd","cov_k","cov_c",
      "base_k","base_c","pairs","q_error","q_prior","q_n","k_sq","c_sq","k_nll","c_nll",
      "count","new_event","true_event")


SPLITS={"main":(0,256),"low":(256,320),"stress":(320,448)}
METHODS=("K","N","I","M","LAST")
CONDITIONS=("X","XB")
PARENTS=("FT2","FT6")
TAGS=("OPEN",)+tuple(mode+"_"+k for mode in CONDITIONS for k in METHODS)
PAIRS=(("M","K"),("M","N"),("M","I"),("M","LAST"),("M","OPEN"),("K","OPEN"),("N","K"),("I","N"))
INDEX={k:i for i,k in enumerate(COLS)}
P_INDEX={k:i for i,k in enumerate(PACK)}


def div(a,b):
    return float(a/b) if b else None


def average(rows):
    return {k:(float(np.mean(q)) if (q:=[z[k] for z in rows if z[k] is not None]) else None) for k in rows[0]}


def event_metrics(block):
    mean=block.mean(0)
    row={k:float(mean[j]) for k,j in INDEX.items()}
    for name in ("","all_"):
        tp,fp,fn=[row[name+col] for col in ("tp","fp","fn")]
        row.update({name+"f1":div(2*tp,2*tp+fp+fn),name+"precision":div(tp,tp+fp),name+"recall":div(tp,tp+fn)})
    for k in ("time_abs","time_signed"):
        row[k]=div(row[k],row["tp"])
    return row


def packet_metrics(block):
    # One row per seed, condition and time. Reference survivor pairs are the same across arms.
    r={k:float(block[:,i].sum()) for k,i in P_INDEX.items()}
    result={}
    for k,v in r.items():
        if k in ("k_abs","c_abs","k_sd","c_sd","cov_k","cov_c","base_k","base_c","k_sq","c_sq","k_nll","c_nll"):
            result[k]=div(v,r["pairs"])
        elif k in ("q_error","q_prior"):
            result[k]=div(v,r["q_n"])
        else:
            result[k]=v/len(block)
    return result


def contrast(data,sources=50000,random=2026127150):
    keys=[]
    arrays=[]
    for p in PARENTS:
        for mode in CONDITIONS:
            for a,b in PAIRS:
                l,r=mode+"_"+a,mode+"_"+b if b!="OPEN" else b
                one,base=data[p][l],data[p][r]
                x,y=one[:,:,INDEX["pos"]],base[:,:,INDEX["pos"]]
                delta=x-y
                keys.append(dict(prior=p,mode=mode,left=a,right=b,position=float(x.mean()),baseline=float(y.mean()),
                                delta=float(delta.mean()),relative=float(delta.mean()/y.mean()),
                                velocity=float(one[:,:,INDEX["vel"]].mean()/base[:,:,INDEX["vel"]].mean()-1.),
                                window=float(one[:,:,INDEX["window"]].mean()/base[:,:,INDEX["window"]].mean()-1.),
                                kinetic=float(one[:,:,INDEX["kin_abs"]].mean()/base[:,:,INDEX["kin_abs"]].mean()-1.),
                                wins=int((delta.mean(0)<0).sum()),better=int((delta.mean(1)<0).sum()),n=len(x)))
                arrays.append(delta)
    n,s=x.shape
    mat=np.stack(arrays,-1).reshape(n,-1)
    gen=np.random.default_rng(random)
    draws=[]
    batch=500
    assert sources%batch==0
    for j in range(sources//batch):
        ids=gen.integers(0,n,(batch,n))
        seeds=gen.integers(0,s,(batch,s))
        count=np.bincount((ids+n*np.arange(batch)[:,None]).ravel(),minlength=batch*n).reshape(batch,n)
        vals=(count.astype(np.float64)@mat).reshape(batch,s,-1)/n
        draws.append(np.take_along_axis(vals,seeds[:,:,None],axis=1).mean(1))
    quant=np.quantile(np.concatenate(draws),[.025,.975,.0125,.9875,.00625,.99375],axis=0)
    for i,row in enumerate(keys):
        for j,name in enumerate(("lo","hi","lo975","hi975","lo9875","hi9875")):
            row[name]=float(quant[j,i])
    return keys


def decisions(contrasts,metrics):
    z={(r["prior"],r["group"],r["tag"]):r for r in metrics}
    outcomes=[]
    for row in contrasts:
        a,b=row["left"],row["right"]
        if a!="M" or b not in ("K","N","I"):
            continue
        prior,mode=row["prior"],row["mode"]
        x=mode+"_M"
        y=mode+"_"+b
        f1=z[prior,"main",x]["f1"]-z[prior,"main",y]["f1"]
        low=z[prior,"low",x]["all_fp"]
        suffix="975" if b=="I" else "9875"
        quality=dict(position=row["hi"+suffix]<0 and row["wins"]>=6,speed_error=row["velocity"]<=.02,
                     f1_ok=f1>=-.01,no_false=low==0.)
        outcomes.append(dict(prior=prior,mode=mode,ref=b,ci=97.5 if b=="I" else 98.75,
                        lo=row["lo"+suffix],hi=row["hi"+suffix],difference=row["delta"],relative=row["relative"],
                        wins=row["wins"],velocity=row["velocity"],f1=f1,low_fp=low,**quality,passed=all(quality.values())))
    return outcomes
