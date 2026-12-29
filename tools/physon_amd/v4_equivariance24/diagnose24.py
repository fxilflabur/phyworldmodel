"""Non-score smoke checks on the cloud CPU. Never modify the registered score configuration."""
from env24 import ROOT,runtime
import torch,sys

@torch.no_grad()
def main():
    app=runtime(101,"cpu")
    from train24 import load_model
    from compare24 import assay,trial,quality
    from checkpoint24 import encode,resume,exchange
    models={v:load_model(101,v,"cpu") for v in ("set","slot")}
    for i,panel in enumerate(sys.argv[1:]):
        inputs=assay(app,"development",panel,2048+i,1)
        m,_,p,frames,truth,perm,ref,err=inputs
        results,info,extra=trial(app,inputs,models,{v:(1.,.45) for v in models},True)
        z={k:extra["set"][k] for k in ("prob","gaps","absent")}
        record=encode(app,m,p,z,extra["checkpoint"])
        outcome=resume(app,exchange(app,record,perm))
        print("PROBE",panel,quality(results),"exchange",(outcome["x"]-extra["set"]["x"][:,21:]).abs().max().item(),flush=True)


if __name__=="__main__":
    main()
