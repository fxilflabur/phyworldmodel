"""Audit and freeze extra training and calibration before generating new cases."""
from gate32 import S,W,R,digest,persist,read,success
from window_data import FT
from summarize4 import table,validate_record
from choose4 import SEEDS
from window_train import CODES
from statistics import mean
import json


def close():
    for p,n in (("pilot",1),("adapt",4),("adapt-eval",12),("refit",16),("refit-eval",16)):
        success(p,n)
    choice=read(R/"choose.json")
    assert choice["parent"]==digest(FT/"records/frozen.json") and choice["champion"]=="STE"
    assert choice["at"]<read(R/"refit/queue.json")["registered"]
    fits=[]
    dev=[]
    weights={}
    policies={}
    for phase,seeds in (("adapt",SEEDS),("refit",range(101,117))):
        for s in seeds:
            train=read(R/phase/f"{phase}_{s}.json")["result"]
            upstream=("screen" if phase=="adapt" else "fit")+f"_C_{s}.pt"
            assert train["prior"]==read(FT/"records/frozen.json")["weights"][upstream]
            assert {z["kind"] for z in train["runs"]}==(set(CODES) if phase=="adapt" else {"STE"})
            for item in train["runs"]:
                kind=item["kind"]
                name=f"{phase}_{kind}_{s}.pt"
                eval_path=R/(phase+"-eval")/f"dev{kind}_{s}.json"
                record=read(eval_path)["result"]
                validate_record(record)
                assert item["weights"]==digest(S/"models"/name)==record["weights"]
                weights[name]=item["weights"]
                policies[str(eval_path.relative_to(R))]=digest(eval_path)
                fits.append(dict(phase=phase,method=kind,seed=s,epochs=item["epochs"],batch=item["batch"],
                                 best=item["best"],chosen=item["chosen"],rate=item["rate"],train_s=item["compute_s"],
                                 wall_s=item["wall_s"],peak_mib=item["peak_mib"],delta=item["delta"],
                                 score=record["objective"]))
                for t,z in record["summary"].items():
                    for key,x in z["dev"].items():
                        timing=x["timing"]
                        dev.append(dict(phase=phase,method=kind,seed=s,origin=int(t)//4,path=key,
                                        limit=z["calibration"]["limit"],scale=z["calibration"]["scale"],
                                        seconds=timing["seconds"],**{k:v for k,v in x.items() if k not in ("timing","valid")}))
    assert len(weights)==len(set(weights.values()))==28
    programs={str(f.relative_to(W)):digest(f) for item in ("src","protocol") for f in (W/item).glob("*") if f.is_file()}
    (R/"tables").mkdir()
    table("fit",fits)
    table("dev",dev)
    persist("frozen",dict(stage="FT2",parent=choice["parent"],weights=weights,policies=policies,programs=programs,
                          choice=digest(R/"choose.json"),champion="STE",seeds=list(range(101,117))))
    with (R/"tables/summary.json").open("x",encoding="utf8") as f:
        json.dump(dict(stage="FT2",champion="STE",models=28,trajectories=0,substeps=0,
                       role="development and calibration only",fit_score=mean(z["score"] for z in fits if z["phase"]=="refit")),
                  f,indent=2,allow_nan=False)
        f.write("\n")
    print("FT2",len(weights),digest(R/"frozen.json"),flush=True)


if __name__=="__main__":
    close()
