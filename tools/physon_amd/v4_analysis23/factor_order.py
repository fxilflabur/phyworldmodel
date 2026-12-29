"""The missing crossed treatment: old or new material weights x raw or sorted inverse coding."""
import sys,os,hashlib,time
from pathlib import Path
import torch,numpy as np
ENTRY="6a34fbaaa5ff77f4d40abf2a9c9acb664095f9b1d06637e7a892f39e1db327ef"
PIN="915ab3c123e1f84c0e119d15829a1ba13bca5d88ddd40f71d98b95ab0d35e735"
PATH=Path(os.environ["FT_ROOT"])/"bundles"/ENTRY[:16]
sys.path.insert(0,str(PATH))
import bridge
from common import ROOT,SEEDS,RECEIPT,save,read,sha,write,timed,solid,numpy,runtime


def settings():
    assert sha(PATH/"manifest.json")==ENTRY and sha(ROOT/"private/integration/lock.json")==PIN
    for k,h in read(PATH/"manifest.json").items():
        assert sha(PATH/k)==h
    return dict(version=ENTRY,source=sha(__file__),protocol=sha(PATH.parent/"order.md"),base=PIN,
                starts=[4096,4128],n=32,panel="cross",seeds=list(SEEDS),arms=["old","old_sorted","new","new_sorted"])


@torch.no_grad()
def main(digest):
    fp=ROOT/"private/integration/order_lock.json"
    assert sha(fp)==digest and settings()==read(fp)
    out=RECEIPT/"factor"
    out.mkdir()
    h=read(fp)
    with timed("models"):
        apps={s:runtime(s) for s in SEEDS}
        from memory22 import sequential,drive,suffix
        from run22 import scores
        new={s:bridge.network(apps[s],"broad",read(bridge.WORK/"lock.json")["weights"]) for s in SEEDS}
    rows=[]
    for start in h["starts"]:
        begin=time.monotonic()
        with timed("acquisition",64,start=start):
            shown,(internal,ref,res)=bridge.acquire(apps[101],"cross",start,32,True)
            m,_,p,_=shown
            assert (p["materials"][:,0,0]>p["materials"][:,1,0]).all()
        details=[]
        checks=[]
        with timed("causal",64*4*len(SEEDS),start=start):
            for s in SEEDS:
                app=apps[s]
                data={}
                for arm in h["arms"]:
                    model=solid(app) if arm.startswith("old") else new[s]
                    z=bridge.infer(app,shown,model,arm.endswith("_sorted"))
                    w=sequential(m,p,z,model)
                    y=suffix(m,w,drive(m,p))
                    q=scores(m,y,ref)
                    q.update(material=(z["material"]-internal["material"]).square().mean(1),
                             brier=(z["prob"]-internal["absent"].float()).square().mean(1))
                    data.update({arm+"_"+k:numpy(v) for k,v in q.items()})
                    checks.append(float(y["residual"].max()))
                    del y,w
                details.append(data)
        assert max(checks+[res,float(ref["residual"].max())])<=2.e-5
        f=out/f"order_{start}.npz"
        save(f,{k:np.stack([d[k] for d in details]) for k in sorted(details[0])})
        rows.append(dict(start=start,name=f.name,n=32,sha=sha(f),max_residual=max(checks),
                         probe=res,reference=float(ref["residual"].max()),elapsed=time.monotonic()-begin))
        print("COMPLETE",start,rows[-1],flush=True)
    write(out/"index.json",dict(lock=digest,rows=rows))


if __name__=="__main__":
    if sys.argv[1]=="seal":
        fp=ROOT/"private/integration/order_lock.json"
        write(fp,settings())
        print("LOCK",sha(fp))
    else:
        main(sys.argv[1])
