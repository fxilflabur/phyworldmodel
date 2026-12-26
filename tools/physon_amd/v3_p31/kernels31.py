"""One-factor single-query kernel comparison on identical P2 fit windows."""
import torch
import numpy as np
from common import W,read_json
import fit31
import model31 as M


def compare(seed):
    torch.manual_seed(seed)
    t=M.LastAttention().cuda()
    samples=torch.randn(16,137,96,device="cuda",requires_grad=True)
    args=(samples,*tuple(t.parameters()))
    trace={}
    torch.set_float32_matmul_precision("highest")
    full=t.full(samples)
    g1=torch.autograd.grad(full.square().mean(),args)
    for variant in ("sdpa","batched","direct"):
        t.kernel=variant
        last=t.last(samples[-1],t.project(samples))
        g2=torch.autograd.grad(last.square().mean(),args)
        grads=max(float((x-y).abs().max()) for x,y in zip(g1,g2))
        gap=float((full-last).detach().abs().max())
        assert gap<1.e-5 and grads<1.e-6
        trace[variant]=dict(output_max=gap,grad_max=grads)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
    fit=M.old_data("fit")
    gen=torch.Generator(device="cuda").manual_seed(42264)
    batches=list(torch.randperm(608*30,device="cuda",generator=gen)[:7*608].split(608))
    trials=[]
    micro=152
    for variant in ("sdpa","batched","direct"):
        trial=fit31.unit_probe("T",seed,fit,batches,micro,False,2,5,kernel=variant)
        trial["kernel"]=variant
        old=np.array(trials[0]["trace"] if trials else trial["trace"])
        new=np.array(trial["trace"])
        trial["relative_loss"]=float(np.abs(new[:,0]-old[:,0]).mean()/np.abs(old[:,0]).mean())
        trial["first_norm_rel"]=float(abs(new[0,1]/old[0,1]-1))
        trial["qualified"]=trial["relative_loss"]<.02 and trial["first_norm_rel"]<.02
        trials.append(trial)
    best=max((a for a in trials if a["qualified"]),key=lambda a:a["samples_per_s"])
    ref=read_json(W/"records/bench/benchT_42.json")["result"]["selected"]
    selected={"kernel":"sdpa",**ref}
    if best["kernel"]!="sdpa" and best["samples_per_s"]>1.05*ref["samples_per_s"]:
        variants=[best]
        for factor in [1,2,4]:
            if factor>1 and best["peak_mib"]*factor*1.1>25500:
                continue
            for graph in ([True] if factor==1 else [False,True]):
                cur=fit31.unit_probe("T",seed,fit,batches,micro*factor,graph,2,5,kernel=best["kernel"])
                diff=np.asarray(cur["trace"])-np.asarray(best["trace"])
                cur["kernel"]=best["kernel"]
                cur["relative_loss"]=float(abs(diff[:,0]).mean()/np.abs(np.asarray(best["trace"])[:,0]).mean())
                cur["qualified"]=cur["relative_loss"]<.02
                trials.append(cur)
                if cur["qualified"]:
                    variants.append(cur)
        selected={k:max(variants,key=lambda a:a["samples_per_s"])[k] for k in
                  ("kernel","graph","micro","samples_per_s")}
    print("KERNEL_SELECTED",selected,flush=True)
    return dict(arms=trace,trials=trials,selected=selected)
