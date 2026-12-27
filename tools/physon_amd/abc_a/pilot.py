"""Single-card benchmark. Do not use evaluation sources."""
import torch
from trial import STEPS, LINE, prior, profile, checkout, now
import mechanics as M


@torch.no_grad()
def pilot(seed):
    m=M.mesh()
    net,limit=prior(m,seed)
    at=STEPS[0]
    obs,u,c,p,t,r=M.make(m,"bench",0,4,at)
    z=M.observe(m,net,obs,u,at)
    h=M.drive(m,c,p,at)
    ref=M.advance_ref(m,c,r,t,128,h)
    old=M.F.forecast(m,net,obs,u,at,limit=limit[at],stop=at+128)
    fn=lambda **kw:M.rollout(m,c,h,z,net,limit[at],**kw)
    new=fn()
    # The published forecast returns x, velocity, first, and cumulative hazard.
    # Damage is internal there. Check it on the restart test below.
    M.equal(new,old,("x","v","first"))
    assert torch.equal(new["haz"],old["cum"][:,-1])
    M.equal(new,fn(checkpoint=(20,43,96)),("x","v","first","damage","haz"))
    locked=fn(schedule=new["first"])
    M.equal(locked,new)
    truth=M.rollout(m,c,h,dict(z,v=r["v"]),net,limit[at],schedule=ref["first"],oracle_k=t["k"])
    M.equal(truth,ref)
    # Verify a future first-hit field never enters the ordinary interface.
    bad=dict(obs,first=obs["first"].clone())
    bad["first"][0,0]=at+1
    try:
        M.observe(m,net,bad,u,at)
    except AssertionError:
        pass
    else:
        raise RuntimeError("future leak")
    print("release/checkpoint/locked/oracle/input checks passed",flush=True)
    tests=[]
    for bs in (16,32,64):
        streams=[]
        torch.cuda.empty_cache()
        for a in range(4):
            ob,uu,cc,pp,tt,rr=M.make(m,"bench",64+64*a,bs,128)
            hh=M.drive(m,cc,pp,128,"left" if LINE=="a" else "load",LINE=="a")
            streams.append((ob,uu,cc,hh))
        def bench(i):
            ob,uu,cc,hh=streams[i]
            state=M.observe(m,net,ob,uu,128)
            return M.rollout(m,cc,hh,state,net,limit[128])
        trial=profile(bench,bs,bs,1,3)
        tests.append(trial)
        print("warm baseline",trial,flush=True)
        del streams
    return dict(status="PASS",line=LINE,source=checkout(),trials=tests,old_match=True,reload=True,
                release_trajectories=4,reloads=[20,43,96],oracle_exact=True,locked_exact=True,
                rejects_future=True,benchmark_rollouts=4*sum((16,32,64)),
                best=max(tests,key=lambda t:t["rate"])["batch"])
