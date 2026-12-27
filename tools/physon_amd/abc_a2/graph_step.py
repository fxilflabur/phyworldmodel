"""Only the fixed-shape forward/backward is captured. The optimizer and checks remain outside."""
import torch
from learn2 import losses,train_step,cache,model,permutation,LR,ARMS
from trial import now,prior,read,RECORD,LINE
import mechanics as M


class Replay:
    def __init__(self,m,net,opt,z,ids,arm):
        self.net=net
        self.opt=opt
        self.ids=ids.clone()
        self.graph=torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph):
            self.values=losses(m,net,z,self.ids,arm)
            self.values[0].backward()

    def __call__(self,idx):
        self.ids.copy_(idx)
        self.graph.replay()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),.6,error_if_nonfinite=True)
        self.opt.step()
        return self.values.detach().clone()


def compare(seed):
    m=M.mesh()
    base,limits=prior(m,seed)
    z,info=cache(m,base,limits,"bench",32)
    bs=read(RECORD/f"{LINE}-traincheck/speed_101.json")["result"]["batch"]
    g=torch.Generator(device="cuda").manual_seed(7001)
    seq=permutation(len(z["x"]),bs,g)
    results=[]
    for arm in ARMS:
        stats=[]
        ref=None
        for capture in (False,True):
            torch.cuda.empty_cache()
            net=model(base)
            opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.001,fused=True)
            warm=[]
            for j in seq[:3]:warm.append(train_step(m,net,opt,z,j,arm))
            start=now()
            step=Replay(m,net,opt,z,seq[3],arm) if capture else lambda ids:train_step(m,net,opt,z,ids,arm)
            setup=now()-start
            torch.cuda.reset_peak_memory_stats()
            v=[step(seq[3])]
            before=now()
            v.extend(step(ix) for ix in seq[4:])
            secs=now()-before
            values=torch.stack(warm+v)
            state=torch.cat([p.flatten() for p in net.parameters()]).detach()
            if ref is None:
                ref=(values,state)
            else:
                eq=bool(torch.equal(values,ref[0]) and torch.equal(state,ref[1]))
            stats.append(dict(setup_s=setup,batch=bs,steps=len(seq)-4,wall_s=secs,rate=(len(seq)-4)*bs/secs,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))
            del step,opt,net
        row=dict(arm=arm,exact=eq,eager=stats[0],graph=stats[1],
                 take=eq and stats[1]["rate"]>stats[0]["rate"]*1.05)
        results.append(row)
        print(row,flush=True)
    return dict(trials=results,work_units=len(z["x"])*2*len(ARMS),cache=info)
