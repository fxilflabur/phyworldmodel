"""Select an optional continuation using closed-loop development results, never test records."""
from gate32 import W,S,R,digest,success,persist,read
from statistics import mean
from window_data import FT,FS
from window_train import CODES
from summarize4 import validate_record

SEEDS=tuple(range(201,205))


def evaluate(c,s):
    folder=FT/"records/screen-eval" if c=="C" else R/"adapt-eval"
    f=folder/f"validateC_{s}.json" if c=="C" else folder/f"dev{c}_{s}.json"
    q=read(f)["result"]
    assert q["seed"]==s and q["model"]==c
    validate_record(q)
    return q


def select():
    success("pilot",1)
    success("adapt",4)
    success("adapt-eval",12)
    results={}
    for c in ("C",*CODES):
        group=[evaluate(c,s) for s in SEEDS]
        rates={"score":mean(x["objective"] for x in group)}
        for key in ("76","128"):
            rates[key]={k:mean(x["summary"][key]["dev"]["write"][k] for x in group)
                        for k in ("end","p16","velocity","f1","nll","criteria","window")}
        results[c]=rates
    low=min(results,key=lambda k:results[k]["score"])
    improvement=1-results[low]["score"]/results["C"]["score"]
    v=[1-results[low][key]["velocity"]/results["C"][key]["velocity"] for key in ("76","128")]
    winner="C" if improvement<.005 and max(v)<.02 else low
    persist("choose",dict(statistics=results,minimum=low,champion=winner,reduction=improvement,
                          velocity_reduction=v,cutoffs=[.005,.02],seeds=SEEDS,untouched=True,
                          parent=digest(FT/"records/frozen.json"),script=digest(W/"src/choose4.py")))
    print("SELECTION",results,low,winner,flush=True)


if __name__=="__main__":
    select()
