"""Shared fixed-size CUDA training and matched throughput experiments."""
import time
import numpy as np
import torch
from common import now, timings, cpu_state


class Step:
    """Capture forward + backward only. Optimizer and LR schedule remain outside."""
    def __init__(self, model, objective, example, lr, wd=1e-4, graph=False):
        self.model = model
        self.objective = objective
        self.args = [v.clone() for v in example]
        self.opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd, fused=True)
        self.graph = None
        self.params=list(model.parameters())
        self.lr = lr
        if graph:
            self.graph=torch.cuda.CUDAGraph()
            s=torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._backward()
            torch.cuda.current_stream().wait_stream(s)
            self.opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(self.graph):
                self.static_out=self._backward()

    def _backward(self):
        self.opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            loss = self.objective(self.model,*self.args)
        loss.backward()
        return loss.detach()

    def __call__(self, args, progress):
        for old,new in zip(self.args,args):
            old.copy_(new)
        if self.graph is not None:
            self.graph.replay()
            loss = self.static_out
        else:
            loss = self._backward()
        torch.nn.utils.clip_grad_norm_(self.params,2.,foreach=True)
        self.opt.param_groups[0]["lr"] = self.lr * (0.02+0.98*0.5*(1+np.cos(np.pi*progress)))
        self.opt.step()
        return loss


def benchmark(make_model, objective, batches, lr, warm=6, reps=20):
    n=len(batches[0][0])
    assert len(batches)>=warm+reps
    seed_state=cpu_state(make_model())
    out={}
    ref=None
    for graph in [False,True]:
        torch.cuda.empty_cache()
        start=now()
        model=make_model()
        model.load_state_dict(seed_state)
        step=Step(model,objective,batches[0],lr,graph=graph)
        losses=torch.empty(warm+reps,device="cuda")
        def cb(i):
            losses[i]=step(batches[i],i/(warm+reps))
        stats=timings(cb,warm,reps,n)
        stats["including_capture_and_warmup_s"]=now()-start
        trace=losses.cpu().numpy().astype(np.float64)
        assert np.isfinite(trace).all()
        stats["loss_trace"] = trace.tolist()
        if ref is None:
            ref=trace
        else:
            stats["mean_loss_relative_difference"]=float(np.abs(trace-ref).mean()/max(1e-8,np.abs(ref).mean()))
        out["graph" if graph else "eager"]=stats
        del step, model, cb
    ratio=out["graph"]["rate"]/out["eager"]["rate"]
    out["speedup"]=ratio
    out["selected"]="graph" if ratio>1.02 and out["graph"]["mean_loss_relative_difference"]<.03 else "eager"
    return out
