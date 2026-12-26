"""Reconcile the full training family, calibrated policies, and deployment perturbation probes."""
import csv
from statistics import mean
from gate32 import R,S,W,success,read,digest,persist
from inputs4 import pins
from decide4 import LIMITS,SCALES,SCALE_REF,COEF

SETS=(("screen","screen-eval",("H","C"),range(201,205)),
      ("fit","fit-eval",("C",),range(101,117)),("ablate","ablate-eval",("Cself","Cnow"),range(101,109)))


def table(k,rows):
    with (R/f"tables/{k}.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def validate_record(rec):
    assert rec["source"]==["cal","dev"]
    assert tuple(rec["limits"])==LIMITS and tuple(rec["scales"])==SCALES
    for k in ("76","128"):
        t=rec["summary"][k]
        grid=t["calibration"]["grid"]
        assert [v["limit"] for v in grid]==list(LIMITS)
        for z in grid:
            p=z["score"]
            vals=[p["p8"],p["p16"],p["end"],p["velocity"],p["window"],1-p["f1"]]
            assert abs(sum(c*v/n for c,v,n in zip(COEF,vals,SCALE_REF[int(k)]))-p["criteria"])<1.e-9
            assert SCALES[z["nll"].index(min(z["nll"]))]==z["scale"]
        choice=min(grid,key=lambda v:(v["score"]["criteria"],v["limit"]))
        for name in ("limit","scale"):
            assert choice[name]==rec["controls"][k][name]==t["calibration"][name]
    assert abs(rec["objective"]-mean(t["dev"]["write"]["criteria"] for t in rec["summary"].values()))<1.e-10


def main():
    pins()
    pairs=[]
    fits=[]
    gauges=[]
    weights={}
    parameters={}
    screened={}
    for name,phase,codes,seeds in SETS:
        success(name,len(codes)*len(seeds))
        success(phase,len(codes)*len(seeds))
        for code in codes:
            values=[]
            for seed in seeds:
                rec=read(R/name/f"train{code}_{seed}.json")["result"]
                w=S/f"models/{name}_{code}_{seed}.pt"
                evaluation=R/phase/f"validate{code}_{seed}.json"
                check=read(evaluation)["result"]
                validate_record(check)
                assert rec["model"]==check["model"]==code and rec["phase"]==check["phase"]==name
                assert rec["weights"]==digest(w)==check["weights"]
                assert rec["parameters"]==43060 and rec["updates"]==4096
                weights[w.name]=rec["weights"]
                parameters[str(evaluation.relative_to(R))]=digest(evaluation)
                key=dict(phase=name,model=code,seed=seed)
                fits.append(dict(**key,init=rec["init_sha"],epochs=rec["epochs"],best_epoch=rec["best_epoch"],
                                 best=rec["best"],time=rec["train_s"],rate=rec["rate"],peak=rec["peak_mib"],
                                 closed_loop=check["objective"]))
                values.append(check["objective"])
                for k,v in check["summary"].items():
                    sel=v["calibration"]
                    for candidate in sel["grid"]:
                        gauges.append(dict(**key,origin=int(k)//4,limit=candidate["limit"],scale=candidate["scale"],
                                           chosen=candidate["limit"]==sel["limit"],**candidate["score"]))
                    for path,item in v["dev"].items():
                        t=item["timing"]
                        pairs.append(dict(**key,origin=int(k)//4,path=path,limit=sel["limit"],scale=sel["scale"],
                                          seconds=t["seconds"],**{l:z for l,z in item.items() if l not in ("timing","valid")}))
            if name=="screen":
                screened[code]=mean(values)
    assert min(screened,key=screened.get)=="C"
    assert len(weights)==len(set(weights.values()))==40
    for s in range(101,109):
        assert len({v["init"] for v in fits if v["seed"]==s})==1
    (R/"tables").mkdir()
    table("fit",fits)
    table("dev",pairs)
    table("calibration",gauges)
    programs={str(f.relative_to(W)):digest(f) for folder in ("src","protocol") for f in (W/folder).glob("*") if f.is_file()}
    persist("frozen",dict(stage="FT1",weights=weights,policies=parameters,programs=programs,
                          sources=digest(R/"sources.json"),packed=digest(R/"packed.json"),screens=screened,
                          champion="C",seeds=list(range(101,117)),ablation=list(range(101,109))))
    with (R/"tables/summary.json").open("x",encoding="utf8") as f:
        import json
        json.dump(dict(stage="FT1",weights=len(weights),chosen="C",screen=screened,
                       trajectories=0,substeps=0,role="training/calibration/development only"),f,indent=2)
        f.write("\n")
    print("FT1 frozen",screened,len(weights),digest(R/"frozen.json"),flush=True)


if __name__=="__main__":
    main()
