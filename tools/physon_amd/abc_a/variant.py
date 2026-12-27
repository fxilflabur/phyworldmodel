"""Select only an accelerator that preserves the complete trained rollout, not just a micro-kernel."""
import copy
import sys
import torch
from torch import nn
from trial import BASE,S,RECORD,digest,read,prior,now,SEEDS
from adapt import expand_net
import mechanics as M

ACC=BASE.parent/"physon-ft-cuda"
SHA="9c59dc671b437b5a7ee80d9144c7f747ab1a4542b01a0aa295e3bc94a54875db"


def fingerprints():
    return {"archive":SHA,**{p.name:digest(p) for p in sorted((ACC/"engine").glob("*.py"))}}


def accelerate(net):
    import triton
    sys.path.append(str(ACC/"engine"))
    import chunked
    details=read(ACC/"manifest.json")["acceleration"]
    assert details["environment"]==[torch.cuda.get_device_name(),str(torch.__version__),str(torch.version.cuda),str(triton.__version__)]
    proto=copy.deepcopy(net).eval()
    # The adapter changes only the input projection, outside the fused kernels.
    proto.now=nn.Linear(8,32).cuda()
    fast=chunked.chunked(proto,details["configuration"],details["batch64"])
    fast.now=copy.deepcopy(net.now)
    return fast.eval().requires_grad_(False)


def candidate(net,seed,arm):
    new=expand_net(net)
    phase="a-fitdev" if seed<103 else "a-fit"
    f=S/"models"/f"{arm}_{seed}.pt"
    r=read(RECORD/phase/f"fit_{seed}.json")["result"]
    assert digest(f)==r["weights"][f.name]
    v=torch.load(f,weights_only=True,map_location="cpu")
    new.load_state_dict(v["state"],strict=True)
    assert (v["meta"]["action_norm"]>0)==(arm=="act")
    return new.requires_grad_(False).eval()


@torch.no_grad()
def test(seed):
    from intervene import isolation
    m=M.mesh()
    base,limits=prior(m,seed)
    models={"base":base,"act":candidate(base,seed,"act"),"masked":candidate(base,seed,"masked")}
    cut=isolation(seed,models["act"])
    results=[]
    for arm,model in models.items():
        fast=accelerate(model)
        for at,clamp in ((76,True),(128,False)):
            ob,u,c,p,t,r=M.make(m,"bench",448+at,64,at)
            h=M.drive(m,c,p,at,"left",clamp)
            def fn(net,checkpoint=()):
                return M.rollout(m,c,h,M.observe(m,net,ob,u,at),net,limits[at],access=arm,checkpoint=checkpoint)
            if at==76:
                warm=fn(fast)
                del warm
            ts=[];vs=[]
            for k in (0,1) if at==76 else (1,0):
                tick=now()
                vs.append(fn([model,fast][k]))
                ts.append(now()-tick)
            M.equal(vs[0],vs[1],("x","v","first","damage","haz"))
            if at==128:ts.reverse()
            if arm=="act":
                restarted=fn(model,checkpoint=(16,49,112))
                M.equal(vs[0],restarted,("x","v","first","damage","haz"))
            row=dict(arm=arm,at=at,standard=ts[0],accelerated=ts[1],exact=True,resumed=arm=="act")
            print(row,flush=True)
            results.append(row)
            del vs
    return dict(trials=results,cut=cut,accelerator=fingerprints(),
                enabled=sum(r["accelerated"] for r in results)<.95*sum(r["standard"] for r in results),
                work_units=64*(3+12+2)+cut["work_units"])
