"""Offline FT22 state, replay and comparison commands. Run with the parent runtime on PATH via FT_PARENT."""
import argparse
from pathlib import Path
import numpy as np
import torch
from common import runtime,write,load,save,numpy,ROOT,RECEIPT,solid,estimate,timed,cat,split


def scores(m,y,t):
    b=m.b<m.bound
    x=(y["x"][:,:,:m.bound]-t["x"][:,:,:m.bound]).norm(dim=-1)
    v=(y["v"][:,:,:m.bound]-t["v"][:,:,:m.bound]).norm(dim=-1)
    r,z=t["first"][:,b],y["first"][:,b]
    future=(r>80)&(r<=160)
    pred=(z>80)&(z<=160)
    good=pred&future
    past=(r>0)&(r<=80)
    keep=(z>0)&(z<=80)
    return dict(position=x.mean((1,2)),last=x[:,-1].mean(1),velocity=v.mean((1,2)),
                worst=x.amax((1,2)),actual=past.sum(1),earlier=keep.sum(1),
                oldmatch=(past&keep).sum(1),new=future.sum(1),pred=pred.sum(1),
                tp=good.sum(1),timed=(good&((r-z).abs()<=4)).sum(1),
                hard_loss=((z<=160)&(r>160)).sum(1),miss=((z>160)&(r<=160)).sum(1),
                impulse=(y["impulse"]-t["impulse"]).abs(),energy=(y["energy"]-t["energy"]).abs().mean(1))


def concat(states):
    return {k:(states[0][k] if k in ("res","fault") else torch.cat([z[k] for z in states])) for k in states[0]}


def branch(m,p,est,net,s,arms):
    from memory22 import restore,alter,suffix,clone_state,drive
    streams=[]
    for arm in arms:
        w=restore(m,p,est,net,s,False)
        alter(m,w,arm)
        streams.append(clone_state(w))
    sp=cat([p]*len(arms))
    w=restore(m,sp,cat([est]*len(arms)),net,concat(streams),False)
    dv=drive(m,p)
    controls={t:torch.cat([v if a!="unloaded" else torch.zeros_like(v) for a in arms]) for t,v in dv.items()}
    y=suffix(m,w,controls)
    n=len(p["x"])
    return {a:{k:(v if k in ("residual","violations") else v[j*n:(j+1)*n]) for k,v in y.items()}
            for j,a in enumerate(arms)}


def identical(a,b):
    if set(a)!=set(b):
        raise AssertionError((set(a),set(b)))
    errors={k:float((a[k].double()-b[k].double()).abs().max()) for k in a if not torch.equal(a[k],b[k])}
    if errors:
        raise AssertionError(errors)
    return len(a)


@torch.no_grad()
def pilot():
    import time
    with timed("load"):
        app=runtime()
        import scenes
        from memory22 import sequential,drive,clone_state,encode,decode,restore,alter,suffix,resume,validate
        from transfer20 import checksum
        net=solid(app)
        from bodies10 import STEPS
        assert STEPS==160
    stats=[]
    for j,(panel,n) in enumerate([("base",8),("base",32),("base",32),("long",32),("joint",32),("mild",32)]):
        start=32*j
        with timed("initial",2*n,panel=panel):
            m,rig,_,p,d,images=scenes.prepare(app,"pilot","world",panel,start,n)
            _,est=estimate(app,m,rig,p,images)
            truth=sequential(m,p,scenes.oracle(d),None)
            tgt=suffix(m,truth,drive(m,p))
            w=sequential(m,p,est,net)
            state=clone_state(w)
            validate(m,p,est,state)
            original=suffix(m,w,drive(m,p))
        with timed("recovery",2*n,panel=panel):
            encoded=encode(m,p,est,state,app)
            if j==0:
                fn=RECEIPT/"state.npz"
                save(fn,encoded)
                q=resume(app,fn)
                assert str(q.pop("parent_digest"))==str(encoded["digest"])
                identical(original,q)
                save(RECEIPT/"direct.npz",original)
                tamper={}
                for key in ("state_v","belief_material","state_first","a","network","step"):
                    u={k:v.copy() for k,v in encoded.items()}
                    if key=="network":
                        u[key]=np.array("invalid")
                    else:
                        u[key].flat[0]+=1
                    try:
                        decode(app,u)
                    except ValueError:
                        tamper[key]=True
                    else:
                        raise AssertionError("Accepted damaged checkpoint")
            m2,p2,est2,w2=decode(app,encoded)
            restart=suffix(m2,w2,drive(m2,p2))
            fields=identical(original,restart)
        arms=("keep","heal","shuffle","history","near","unloaded")
        with timed("packed",2*n*len(arms),panel=panel):
            branches=branch(m,p,est,net,state,arms)
        with timed("serial",2*n*len(arms),panel=panel):
            errors={}
            serial={}
            for arm in arms:
                w0=restore(m,p,est,net,state,False)
                alter(m,w0,arm)
                y=suffix(m,w0,drive(m,p) if arm!="unloaded" else {})
                for k in y:
                    if k=="jumps" and arm=="unloaded":
                        assert y[k].shape[1]==0 and not branches[arm][k].any()
                        continue
                    if k not in ("residual","violations") and not torch.equal(y[k],branches[arm][k]):
                        errors[arm+"."+k]=float((y[k]-branches[arm][k]).abs().max())
                serial[arm]=y
        identical(original,serial["keep"])
        print("PACKING CHECK",len(errors),max(errors.values(),default=0.),flush=True)
        branches=serial
        metrics={k:{a:float(b.double().mean()) for a,b in scores(m,v,tgt).items()} for k,v in branches.items() if k!="unloaded"}
        item=dict(shape=m.shape,n=2*n,panel=panel,clock=80,identical=fields,tamper=tamper,metrics=metrics,packing_errors=errors,
                  residual=max(float(v["residual"].max()) for v in branches.values()))
        print("PILOT",panel,fields,"old",metrics["keep"]["actual"],"new",metrics["keep"]["new"],
              {k:round(v["position"],6) for k,v in metrics.items()},flush=True)
        stats.append(item)
        write(RECEIPT/f"pilot_{j}.json",item)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--state",type=Path)
    p.add_argument("--expect",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--unloaded",action="store_true")
    a=p.parse_args()
    if a.pilot:
        pilot()
        return
    if not a.state or not a.out or a.out.exists():
        p.error("Provide a checkpoint and an unused --out path")
    app=runtime(a.seed,a.device)
    from memory22 import resume
    y=resume(app,a.state,not a.unloaded)
    save(a.out,y)
    if a.expect:
        data=load(a.out)
        data.pop("parent_digest")
        v=load(a.expect)
        assert set(v)==set(data)
        for k in v:
            if not np.array_equal(v[k],data[k]):
                raise AssertionError((k,np.abs(v[k]-data[k]).max()))
        print("EXACT",len(v))
    print("OK",str(y["parent_digest"]),y["x"].shape,float(y["residual"].max()))


if __name__=="__main__":
    main()
