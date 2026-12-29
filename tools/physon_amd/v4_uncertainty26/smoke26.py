"""Verify reference parity, exact cold restart and the public scoring representation."""
import torch
import sys
import numpy as np
from setup26 import ROOT,RUN,boot,watch,jsonwrite


def restart(app,name,save=False):
    from common import load,save as put
    from state26 import future,decode
    z=load(ROOT/name/"bank.npz")
    m,p,states,weights=decode(app,z)
    parity={}
    for j,s in enumerate(states):
        out=future(app,m,p,s)
        original=load(ROOT/name/f"path{j}.npz")
        assert set(out)==set(original)
        for key,v in out.items():
            assert np.array_equal(original[key],v.cpu().numpy()),key
        parity[f"branch{j}"]=len(out)
    z["b2_state_x"].flat[5]+=.1
    try:
        decode(app,z)
    except ValueError:
        pass
    else:
        raise AssertionError("Altered checkpoint accepted")
    parity["tamper_rejected"]=True
    print("PARITY",parity,flush=True)
    if save:
        jsonwrite(RUN/"parity.json",parity)


@torch.no_grad()
def main():
    with watch("load"):
        app=boot()[101]
        from common import save
        from acquire26 import measure
        from bank26 import forecast,modules
        from features26 import posterior
        from scores26 import proceed,score
        from state26 import encode
        from recover_r import instrument
        from writeback import predict
        from assess23 import metrics
        nets=modules(app,True)
    if sys.argv[1]=="cold":
        with watch("restart",32):
            restart(app,sys.argv[2],True)
        return
    name=RUN.name
    for j,n in enumerate((4,16,32,64,64,32)):
        with watch("reference",2*n,batch=2*n,j=j):
            shown,world,hidden=measure(app,"pilot","base",10000+j*100,n)
            m,rig,p,images=shown[4:]
        with watch("estimate",2*n,batch=2*n,j=j):
            base=posterior(app,shown)
            model=forecast(app,shown,nets,32.,prior=base)
        with watch("continue",2*n*5,batch=2*n,j=j):
            outputs,record=proceed(app,m,p,model)
        with watch("score",2*n,batch=2*n,j=j):
            ref=world.finish()
            d=score(m,outputs,ref,hidden,model)
            print("SMOKE",n,record,"position",d["position"].mean(0),"material",d["material_mse"].mean(0),
                  "gap",d["gap_count"].mean(0),"weight",d["weights"].mean(0),flush=True)
        if j==0:
            with watch("legacy",2*n):
                z,w,data,_=base
                recovery,gain=nets[-1]
                y=instrument(app,m,p,z,predict(recovery,data),gain,None,w)
                for k in ("x","v","energy"):
                    assert torch.equal(y[k][:,20:],outputs[0][k]),k
                for k in ("first","work","impulse","correction","residual","budget","violations"):
                    assert torch.equal(y[k],outputs[0][k]),k
                for k in ("pair","loss"):
                    assert torch.equal(y[k][:,96:],outputs[0][k]),k
                old=metrics(m,y,ref)
                shared=sorted(set(d).intersection(old))
                for k in shared:
                    assert np.allclose(old[k].cpu().numpy(),d[k][:,0],rtol=1.e-6,atol=1.e-7),k
                weights=model["weights"]
                valid=m.b<m.bound
                truth=ref["first"][:,valid]
                pred=torch.stack([y["first"][:,valid] for y in outputs[:4]],1)
                avg=(((pred>96)&(pred<=160)).float()*weights[:,:,None]).sum(1)
                expected=((avg-((truth>96)&(truth<=160)).float()).square()*(truth>96)).sum(1)
                actual=np.einsum("bi,bij,bj->b",d["weights"],d["gram"],d["weights"])
                assert np.allclose(expected.cpu().numpy(),actual,rtol=1.e-5,atol=1.e-6)
                jsonwrite(RUN/"matched.json",dict(fields=shared,legacy=True,brute_brier=True))
            with watch("save",2*n*4):
                dest=ROOT/name
                save(dest/"bank.npz",encode(app,m,p,model["bank"],weights))
                for k,out in enumerate(outputs[:4]):
                    save(dest/f"path{k}.npz",out)
            restart(app,name)
        del shown,world,outputs,model,base,ref


if __name__=="__main__":
    main()
