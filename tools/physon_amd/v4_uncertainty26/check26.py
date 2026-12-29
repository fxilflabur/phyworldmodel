"""Exercise all geometries, missing/exchanged images and the independent action before lock."""
import sys
import torch
import numpy as np
from setup26 import RUN,ROOT,SEEDS,boot,watch,claim,jsonread,jsonwrite
from run26 import evaluate,split_reference,pulse_reference,same_prefix


@torch.no_grad()
def main():
    app=boot()[101]
    from acquire26 import measure,swap_images
    from bank26 import modules
    from seal26 import metadata
    policy=metadata()
    nets=modules(app,True,policy["weights"])
    for panel in claim("checks",[(k,k) for k in ("held","swap","joint","blank")]):
        n=8
        with watch("integration",2*n,panel=panel):
            shown,ref,h=measure(app,"debug",panel,0,n)
            m,p=shown[4],shown[6]
            clone=split_reference(ref)
            targets={"free":ref.finish()}
            if panel=="held":
                targets["pulse"]=pulse_reference(m,p,clone)
                same_prefix(targets["free"],targets["pulse"],29)
            d,info=evaluate(app,shown,nets,policy,targets,h)
            if panel=="swap":
                other,_=evaluate(app,swap_images(shown),nets,policy,targets,h)
                assert (other["free"]["costs"]!=d["free"]["costs"]).any()
            if panel=="blank":
                assert (d["free"]["mass"]==0).all() and (d["free"]["weights"][:,0]==1.).all()
            print("OK",panel,info,flush=True)
            jsonwrite(ROOT/"checks"/(panel+".json"),dict(n=n,reports=info))


if __name__=="__main__":
    main()
