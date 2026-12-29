"""Two-way paired bootstrap on model seeds and families. Each family contains both hidden twins."""
import os
for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env]="1"
import argparse,hashlib,math
import numpy as np
from panels import RESULT,fetch,lock,put,read,EXTRA

DRAWS=50000
ALPHA=.0125
SEED=2026122923


def divide(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=np.float64),where=np.abs(b)>1.e-15)


def improvement(new,base):
    return divide(base-new,base)


def difference(new,base):
    return new-base


def f1(tp,pred,actual):
    return divide(2.*tp,pred+actual)


def roundjson(x):
    if isinstance(x,dict):
        return {k:roundjson(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [roundjson(t) for t in x]
    if isinstance(x,(bool,np.bool_)):
        return bool(x)
    if isinstance(x,(np.integer,int)):
        return int(x)
    if isinstance(x,(float,np.floating)):
        assert math.isfinite(x)
        return round(float(x),10)
    return x


def draw_weights(rng,batch,n):
    # Equal probability per independent unit. Reuse the draws across all compared arms.
    ix=rng.integers(n,size=(batch,n))
    counts=np.bincount((ix+np.arange(batch)[:,None]*n).ravel(),minlength=batch*n)
    return counts.reshape(batch,n).astype(float)/n


class Paired:
    def __init__(self,d,tag):
        self.data=d
        self.avg={k:v.mean(2) for k,v in d.items()}
        self.raw={k:float(v.mean()) for k,v in d.items()}
        self.rows={}
        self.n=next(iter(self.avg.values())).shape[1]
        self.rng=np.random.default_rng([SEED,int(hashlib.sha256(tag.encode()).hexdigest()[:8],16)])

    def calculate(self,keys,transform):
        fields=sorted(set(keys))
        # S x F x K. Averaging twins before any ratio keeps dependent examples paired.
        values=np.stack([self.avg[k] for k in fields],2)
        s,n,k=values.shape
        assert s==8 and n==self.n
        per_seed=transform(dict(zip(fields,values.mean(1).T)))
        total=transform(dict(zip(fields,values.mean((0,1)))))
        rows={q:np.zeros(DRAWS) for q in total}
        flat=values.transpose(1,0,2).reshape(n,s*k)
        for start in range(0,DRAWS,1000):
            b=min(DRAWS-start,1000)
            seeds=draw_weights(self.rng,b,s)
            families=draw_weights(self.rng,b,n)
            reduced=(families@flat).reshape(b,s,k)
            sampled=(reduced*seeds[:,:,None]).sum(1)
            result=transform(dict(zip(fields,sampled.T)))
            for name in rows:
                rows[name][start:start+b]=result[name]
        for key,array in rows.items():
            per=np.atleast_1d(per_seed[key])
            lower,upper=np.quantile(array,[ALPHA,1.-ALPHA])
            self.rows[key]=dict(value=float(total[key]),lo=float(lower),hi=float(upper),
                favorable_seeds=int((per>0).sum()),by_seed=per.tolist())

    def positive(self,key,threshold):
        row=self.rows[key]
        return bool(row["value"]>=threshold and row["lo"]>0 and row["favorable_seeds"]>=6)

    def record(self):
        return dict(families=self.n,mean=self.raw,paired=self.rows)


def events(panel,d):
    m=Paired(d,"events."+panel)
    keys=["learned_second_both","explicit_second_both","learned_both_both","explicit_both_both",
          "learned_any_none","learned_repeat_first","learned_repeat_late","explicit_repeat_first","explicit_repeat_late",
          "dry_position_both","old_position_both","stream_position_both","old_center_both","stream_center_both",
          "old_velocity_both","stream_velocity_both","old_position_none","stream_position_none",
          "stream_tp_both","stream_pred_both","stream_actual_both","old_tp_both","old_pred_both","old_actual_both"]
    def compare(z):
        return dict(second=z["learned_second_both"]-z["explicit_second_both"],
                    both=z["learned_both_both"]-z["explicit_both_both"],
                    detected=z["learned_second_both"],rule=z["explicit_second_both"],
                    quiet=z["learned_any_none"],repeat_first=z["learned_repeat_first"],
                    repeat_late=z["learned_repeat_late"],early_cost=z["learned_repeat_first"]-z["explicit_repeat_first"],
                    late_cost=z["learned_repeat_late"]-z["explicit_repeat_late"],
                    position=improvement(z["stream_position_both"],z["old_position_both"]),
                    no_observer=improvement(z["stream_position_both"],z["dry_position_both"]),
                    centered=improvement(z["stream_center_both"],z["old_center_both"]),
                    speed=improvement(z["stream_velocity_both"],z["old_velocity_both"]),
                    quiet_motion=improvement(z["stream_position_none"],z["old_position_none"]),
                    f1=f1(z["stream_tp_both"],z["stream_pred_both"],z["stream_actual_both"])-
                       f1(z["old_tp_both"],z["old_pred_both"],z["old_actual_both"]))
    m.calculate(keys,compare)
    q=m.record()
    q["gate"]=m.positive("second",.10) and m.raw["learned_any_none"]<=.05 if panel=="base" else None
    q["tuning_constraint_transfer"]=max(m.raw["learned_repeat_first"],m.raw["learned_repeat_late"])<=.05
    return q


def world(panel,d):
    m=Paired(d,"world."+panel)
    names=("keep","heal","rebond","near","shuffle","history")
    keys=[f"{a}_position" for a in names]
    keys+=[f"{a}_{b}" for a in ("keep","heal","rebond") for b in
           ("response","coast","velocity","new","tp","timed","pred","last")]
    def compare(z):
        def classdiff(mode,a):
            return (f1(z["keep_"+mode],z["keep_pred"],z["keep_new"])-
                    f1(z[a+"_"+mode],z[a+"_pred"],z[a+"_new"]))
        v={a:improvement(z["keep_position"],z[a+"_position"]) for a in names[1:]}
        v.update({a+"_"+k:improvement(z["keep_"+k],z[a+"_"+k])
                  for a in ("heal","rebond") for k in ("response","coast","velocity","last")})
        v.update({a+"_"+k:classdiff(k,a) for a in ("heal","rebond") for k in ("tp","timed")})
        return v
    m.calculate(keys,compare)
    q=m.record()
    avg=m.avg
    count=np.mean(d["keep_actual"],axis=0)
    def wins(field):
        x=(avg[field+"_position"]-avg["keep_position"]).mean(0)
        return dict(win=int((x>1.e-12).sum()),tie=int((abs(x)<=1.e-12).sum()),
                    loss=int((x< -1.e-12).sum()),p10=float(np.quantile(x,.1)),p90=float(np.quantile(x,.9)))
    q["win"]={k:wins(k) for k in names[1:]}
    q["cases"]=dict(total=int(count.size),any_old=int((count>0).sum()),any_pred=int((d["old"]>0).sum()),
                     near_active=int((d["relaxed"]>0).sum()),predicted_trials=d["old"].size)
    q["gate"]=m.positive("heal",.10) if panel in ("base","long") else None
    return q


def breaks(panel,d):
    m=Paired(d,"breaks."+panel)
    names=("original","direct","joint","timing")
    keys=[a+"_"+k for a in names for k in ("tp","same","truth","pred","all_truth","all_pred",
                                               "broad","all_timed","excluded","time_error","position","leakage",
                                               "support","dynamic","initial","earlier","hard","impulse")]
    def compare(z):
        out={}
        for name in names:
            col=lambda k:z[name+"_"+k]
            out[name+"_timed"]=f1(col("tp"),col("pred"),col("truth"))
            out[name+"_untimed"]=f1(col("same"),col("pred"),col("truth"))
            out[name+"_inclusive"]=f1(col("tp"),col("pred")+col("excluded"),col("truth"))
            out[name+"_all"]=f1(col("broad"),col("all_pred"),col("all_truth"))
            out[name+"_all_timed"]=f1(col("all_timed"),col("all_pred"),col("all_truth"))
            out[name+"_time_mae"]=divide(col("time_error"),col("same"))
        for k in ("timed","untimed","inclusive","all","all_timed"):
            out[k]=out["timing_"+k]-out["joint_"+k]
        for a,b,label in (("timing","joint",""),("joint","direct","protect_"),("joint","original","newprior_")):
            for k in ("position","leakage","support","dynamic","initial","earlier","hard","impulse"):
                out[label+k]=improvement(z[a+"_"+k],z[b+"_"+k])
        return out
    m.calculate(keys,compare)
    q=m.record()
    a=d["timing_support"].mean(0)
    b=d["joint_support"].mean(0)
    q["tail"]=dict(total=int(a.size),over=int((a>1.05*b).sum()),ratio=float((a>1.05*b).mean()),
                   p95_difference=float(np.quantile(a-b,.95)),p95_joint=float(np.quantile(b,.95)),
                   p95_timing=float(np.quantile(a,.95)),zero_baseline=int((b==0).sum()))
    numer=d["timing_tp"].mean((0,2))-d["joint_tp"].mean((0,2))
    q["hit_count_wins"]=[int((numer>0).sum()),int((numer==0).sum()),int((numer<0).sum())]
    q["gate"]=(m.positive("timed",.01) and m.raw["timing_position"]<=1.03*m.raw["joint_position"] and
               m.raw["timing_support"]<=1.05*m.raw["joint_support"]) if panel=="long" else None
    return q


def geometry(panel,d):
    m=Paired(d,"geometry."+panel)
    keys=[f"{k}_{a}_position" for k in ("adaptive","allfine") for a in ("fine","heal","coarse","early")]
    keys.extend(("domain_shift","energy_change"))
    def compare(z):
        result={k+"_"+a:improvement(z[f"{k}_fine_position"],z[f"{k}_{a}_position"])
                for k in ("adaptive","allfine") for a in ("heal","coarse","early")}
        result.update(domain_shift=z["domain_shift"],energy=z["energy_change"])
        return result
    m.calculate(keys,compare)
    obj=m.record()
    obj["max"]={k:float(np.abs(d[k]).max()) for k in ("mass","center","linear","angular","energy_change","spin")}
    return obj


def ensemble(panel,d):
    m=Paired(d,"ensemble."+panel)
    keys=["map_position","joint_position","optical_mean","fixed_mean","fixed_brier","optical_brier","oracle_best"]
    def compare(z):
        return dict(map=improvement(z["map_position"],z["joint_position"]),
                    optical=improvement(z["optical_mean"],z["fixed_mean"]),
                    versus_joint=improvement(z["optical_mean"],z["joint_position"]),
                    weighted=improvement(z["fixed_mean"],z["joint_position"]),
                    brier=improvement(z["optical_brier"],z["fixed_brier"]),
                    hindsight=improvement(z["oracle_best"],z["joint_position"]))
    m.calculate(keys,compare)
    obj=m.record()
    obj["votes"]=np.bincount(d["selected"].ravel().astype(int),minlength=4).tolist()
    return obj


STUDIES={"events":events,"world":world,"breaks":breaks,"geometry":geometry,"ensemble":ensemble}


def evaluate(track,check):
    obj={}
    for panel in (EXTRA[track] if track in EXTRA else lock()["panels"][track]):
        d=fetch(track,panel)
        q=roundjson(STUDIES[track](panel,d))
        obj[panel]=q
        selected={"events":"second","world":"heal","breaks":"timed","geometry":"adaptive_coarse","ensemble":"optical"}[track]
        print(track,panel,q["families"],q.get("gate"),{k:v for k,v in q["paired"][selected].items() if k!="by_seed"},flush=True)
    file=RESULT/"summaries"/(track+".json")
    if check:
        expected=read(file)
        def equal(a,b):
            if isinstance(a,dict):
                assert set(a)==set(b)
                for k in a:
                    equal(a[k],b[k])
            elif isinstance(a,(list,float)):
                assert np.allclose(a,b,rtol=1.e-8,atol=3.e-10)
            else:
                assert a==b
        equal(obj,expected)
    else:
        put(file,obj)
    return obj


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("track",choices=[*STUDIES,"all"])
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    for t in STUDIES if a.track=="all" else (a.track,):
        evaluate(t,a.check)
