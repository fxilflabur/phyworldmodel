"""Check the scorer and no-label inference before independent sampling."""
from baseS import boot,acquire,watch,jsonwrite,RUN
from fitS import model
from runS import evaluate
from sealS import meta
import torch


@torch.no_grad()
def main():
    with watch("integration",32):
        rule=meta()
        apps,nets=boot((101,))
        net=model(101)
        shown,ref,_=acquire(apps[101],"debug","square","internal",0,16)
        d,report=evaluate(apps[101],nets[101],net,shown,ref.finish(),rule)
        assert (d["all_sse"]>=0).all()
        jsonwrite(RUN/"verified.json",report)
        print("PASS",report,flush=True)


if __name__=="__main__":
    main()
