"""Audit the complete unfreezing chain, measurement-only motion data and bootstrap outcomes."""
from pathlib import Path
import sys
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC.parent/"v4_sensor"))
from verify_sensor import run,read,sha,result,check_queue,SEEDS,np
R=SRC.parents[2]/"results/amd_v04_motion"
NAMES=["full","raw","fill","all","fill_ste","all_ste"]
PAIRS=[("all_ste","raw"),("all_ste","fill"),("all","fill"),("all_ste","all"),("fill_ste","fill"),
       ("all_ste","fill_ste"),("all","raw"),("fill_ste","raw")]+[(k,"full") for k in NAMES[1:]]


def training(lock):
    assert sha(R/"sources.json")==sha(R.parent/"amd_v04_ft/sources.json")
    root=R.parent/"amd_v04_sensor"
    window=R.parent/"amd_v04_window"
    assert lock["sensor"]==sha(root/"lock.json") and lock["parent"]==sha(window/"frozen.json")
    pilots=check_queue(R,"pilot",1)
    one=check_queue(R,"adapt",8)
    extra=check_queue(R,"train",16)
    assert pilots["finished"]<one["registered"]<one["finished"]<extra["registered"]<extra["finished"]<lock["at"]
    test=result(R,"pilot","pilotAll_101")
    assert test["status"]=="PASS" and test["guard"]["hidden"] and test["guard"]["replay"]
    assert test["guard"]["frames"]==[33,39,47,57] and test["guard"]["examples"]==16
    blocks=["bond_time","bonds","cells","node_time","now","particles"]
    for m in test["methods"].values():
        assert sorted(m["grad"])==blocks and all(v>0 for v in m["grad"].values())
        q=m["trial"]
        pick=q["speedup"]>1.02 and q["graph"]["mean_loss_relative_difference"]<.03
        assert q["selected"]==("graph" if pick else "eager")
    assert len(lock["weights"])==24
    for seed in SEEDS:
        src=read(window/"frozen.json")["weights"][f"refit_STE_{seed}.pt"]
        fill=read(root/"lock.json")["weights"][f"fill_{seed}.pt"]
        joint=lock["weights"][f"all_{seed}.pt"]
        for phase,task,k,parent in (("adapt","fitAll","all",src),("train","freeFill","fill_ste",fill),
                                    ("train","freeAll","all_ste",joint)):
            z=result(R,phase,f"{task}_{seed}")
            rec=z["model"]
            auto=phase=="train"
            ep,n,lr,shuffle=(3,2048,.0001,63000) if auto else (8,4096,.0005,6500)
            assert rec["prior"]==parent and rec["weights"]==lock["weights"][f"{k}_{seed}.pt"]
            assert rec["name"]==k and rec["seed"]==seed and rec["changed"]==blocks and rec["trainable"]==43060
            assert rec["epochs"]==len(rec["history"])==ep and rec["windows"]==n*ep==z["work_units"]
            assert rec["lr"]==lr and rec["batch"]==16 and rec["shuffle"]==shuffle+seed
            assert rec["graph"]==(test["methods"]["ste" if auto else "all"]["trial"]["selected"]=="graph")
            curve=[v["dev"] for v in rec["history"]]
            assert rec["best"]==min(curve) and rec["chosen"]==int(np.argmin(curve))+1
            if auto:
                assert z["train_info"]["windows"]==2048 and z["dev_info"]["windows"]==256


def main(hashes=True):
    run(R,SRC,NAMES,PAIRS,training,6,"Motion",hashes)


if __name__=="__main__":
    main()
