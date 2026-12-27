from scoring import model_manifest
from trial import SEEDS,RECORD,lock,digest,read
from decision import choose
from analysis_shared import records,details


def freeze():
    for phase in ("c-fitdev","c-fit","c-dry","c-cal"):
        assert list(details(RECORD,phase))
    files=model_manifest()
    chosen,table=choose(list(records(RECORD,"c-cal")))
    calib={}
    for idx,seed in enumerate(SEEDS):
        sha=digest(RECORD/f"calibrate_{seed}.json")
        assert sha==read(RECORD/f"c-cal/cal_{idx}.json")["result"]["calibration"]
        calib[str(seed)]=sha
    settings=dict(chosen=chosen,screen=table,calibration=calib,batch=64,bootstrap=50000,
                  rng=43190627,step=256,reference=512,main=256,low=64)
    print(chosen,table,"SEAL",lock(files,settings))


if __name__=="__main__":freeze()
