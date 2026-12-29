"""FT23 training uses new uncut geometries. Timed targets are joined after the predictor ends."""
from common import ROOT, RECEIPT, solid, SEEDS, timed, runtime, write, sha, estimate
import sys,time,torch


@torch.no_grad()
def gather(mode):
    plan={"pilot":(8,16,32,32,32),"fit":(32,)*32,"cal":(32,)*8}
    if mode not in plan:
        raise ValueError(mode)
    out=RECEIPT if mode=="pilot" else ROOT/"private"/f"hazard-{mode}"
    if out!=RECEIPT:
        out.mkdir()
    with timed("runtime"):
        apps={101:runtime()}
        from scenes import prepare,oracle
        from actions19 import action
        from timing23 import run,supervised
        from reconcile20 import reconcile
    meta=[]
    for j,n in enumerate(plan[mode]):
        start=j*32
        seed=SEEDS[(j*3+j//4)%8] if mode!="pilot" else 101
        panel=("base","short","medium","square")[j%4] if mode!="pilot" else "base"
        if seed not in apps:
            apps[seed]=runtime(seed)
        app=apps[seed]
        begin=time.monotonic()
        with timed("sources",n*2,panel=panel,start=start):
            m,rig,_,p,d,survey=prepare(app,mode,"breaks",panel,start,n)
            _,est=estimate(app,m,rig,p,survey)
            net=solid(app)
            aux=app.primary.model("V")
            params=app.policy["volume"][1]
            truth=action(m,p,oracle(d),None,"strike")
        with timed("trace",n*2,panel=panel,start=start):
            prediction=run(m,p,est,net,aux,params,"strike",collect=True,record=False)
            if mode=="pilot":
                matched=reconcile(m,p,est,net,"strike",aux,params)
                for k in ("x","v","energy","first","impulse","budget","residual","violations"):
                    assert torch.equal(prediction[k],matched[k]),k
                del matched
            data=supervised(prediction["traces"],truth["first"])
            assert all(v.isfinite().all() for v in data.values())
        with timed("cache",len(data["live"]),panel=panel,start=start):
            f=out/f"part_{j:03d}.pt"
            with f.open("xb") as w:
                torch.save({k:v.cpu() for k,v in data.items()},w)
            present=(data["target"][...,3]&data["live"]).sum()
            meta.append(dict(name=f.name,sha=sha(f),batch=n*2,n=n,start=start,panel=panel,seed=seed,
                             seconds=time.monotonic()-begin,bytes=f.stat().st_size,
                             timed=int(present),live=int(data["live"].sum()),shape=list(data["context"].shape)))
        print("GATHER23",mode,j,meta[-1],flush=True)
        del prediction,data,truth,est,survey,d
    write(out/"manifest.json",dict(split=mode,source=str(RECEIPT),items=meta))


if __name__=="__main__":
    gather(sys.argv[1])
