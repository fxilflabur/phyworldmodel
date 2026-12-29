"""Independent, non-scoring tests of controls that isolate the response to the next load."""
import torch
from common import timed,RECEIPT,runtime,write


@torch.no_grad()
def main():
    app=runtime()
    from assess22 import experiment
    for panel in ("base","long","joint","mild"):
        with timed("controls_"+panel,64):
            d,info,_=experiment(app,panel,"stressdev",0,32)
            v={k:float(q.mean()) for k,q in d.items()}
            diff=lambda key:float(1.-v["keep_"+key]/max(v["heal_"+key],1.e-12))
            out={k:diff(k) for k in ("position","coast","response")}
            print("CONTROLS",panel,out,"rebond",v["rebond_response"],v["keep_response"],flush=True)
            write(RECEIPT/f"{panel}.json",dict(mean=v,relative=out,info=info))


if __name__=="__main__":
    main()
