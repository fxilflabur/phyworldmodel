"""Additional FT21 development on an independent, wider range of event timing."""
import sys,time,torch
from common import ROOT,RECEIPT,runtime,estimate,SEEDS,write,sha,timed


@torch.no_grad()
def gather(mode):
    counts={"pilot":3,"fit":48,"cal":12}
    out=RECEIPT if mode=="pilot" else ROOT/"private"/f"repeat-{mode}"
    if out!=RECEIPT:
        out.mkdir()
    apps={101:runtime()}
    from stream21 import previous_stream,latest
    from motion_data import recorded,repeats
    from matter16 import specimen
    from volume13 import DATES
    split={"pilot":"pilot","fit":"fit2","cal":"cal2"}[mode]
    rows=[]
    for j in range(counts[mode]):
        n=32
        start=j*n
        panel="base" if mode!="fit" or j%6<4 else ("glitch" if j%6==4 else "noise")
        seed=SEEDS[j%8]
        if seed not in apps:
            apps[seed]=runtime(seed)
        app=apps[seed]
        t=time.monotonic()
        with timed("acquire",n*8,j=j,panel=panel):
            m,rig,p,survey,times,truth,im=recorded(app,split,panel,start,n)
            _,z=estimate(app,m,rig,p,survey)
            p,z=repeats(p,4),repeats(z,4)
        with timed("innovations",n*8,j=j,seed=seed):
            stream=previous_stream(app,m,rig,p,z)
            seq=[]
            for packet in im:
                stream.frame(packet)
                seq.append(latest(stream))
            prediction=stream.finish()
            idx=times.new_tensor(DATES)//4
            motion=[]
            for key in ("x","v"):
                delta=(truth[key]-prediction[key])[:,idx,:m.bound]
                motion.append(specimen(delta-delta.mean(2,keepdim=True),m.axes(p)))
            count=(times[:,None]<times.new_tensor(DATES)[None,:,None]).sum(2)
            done=count>1
            now=done&~torch.cat((torch.zeros_like(done[:,:1]),done[:,:-1]),1)
            recent=now|torch.cat((torch.zeros_like(now[:,:1]),now[:,:-1]),1)
            data=dict(signal=torch.stack(seq,1).half(),target=torch.cat(motion,-1).half(),times=times,
                      labels=torch.stack((now,recent,done),2).float())
            assert all(v.isfinite().all() for v in data.values())
        with timed("cache",n*8,j=j):
            f=out/f"part_{j:03d}.pt"
            with f.open("xb") as w:
                torch.save({k:v.cpu() for k,v in data.items()},w)
            rows.append(dict(name=f.name,sha=sha(f),batch=n*8,n=n,start=start,panel=panel,seed=seed,
                             seconds=time.monotonic()-t,bytes=f.stat().st_size,shape=list(data["signal"].shape)))
        print("REPEAT",mode,j,rows[-1],flush=True)
        del prediction,stream,seq,truth,im,data
    write(out/"manifest.json",dict(split=mode,namespace=split,source=str(RECEIPT),items=rows))


if __name__=="__main__":
    gather(sys.argv[1])
