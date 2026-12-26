"""Fine-tune only temporal bond evidence and the bond input projection.

All physical tokens and the full Transformer dynamics remain in the forward.
"""
import gc
import torch
import numpy as np
import core32 as C
from gate32 import W,R,S,read,digest
from sensor import observed_prefix,replace_features,mark,SensorTransformer
from inputs4 import pins
from physics4 import prepare_mesh,inputs,static_inputs,plan,material_sequence
from load4 import data,exact
from world4 import forecast,strict
from paired4 import load_net
from controls4 import WS,FW,FT
from training import Step,benchmark
from transformer4 import FullTransformer,FULL
from features4 import sample
from train4 import precision,objective_parts
from window_train import teacher

BS=16
EPOCHS=8
LR=.0005


def restore_old(seed):
    assert seed in range(101,109)
    f=FW/"records/frozen.json"
    assert digest(f)=="a471e573786758f9f1499c539a4d43293acb9c7c2ff24297b3ed059c1b3b4ed8"
    assert digest(WS/f"models/refit_STE_{seed}.pt")==read(f)["weights"][f"refit_STE_{seed}.pt"]
    return load_net(seed)


def model(source):
    net=FullTransformer("C")
    net.load_state_dict(source.state_dict())
    net.requires_grad_(False)
    net.bond_time.requires_grad_(True)
    net.bonds.embed.requires_grad_(True)
    return net.cuda()


def samples(m,z,idx,marked):
    # 4 late windows for each sensor condition. Measurements are masked BEFORE any learned layer.
    i=idx//8
    j=idx%4+4
    gap=(idx%8)<4
    x,y=sample(m,z,8*i+j)
    a,b=replace_features(x["material"],x["initial"],z["initial"][i,0].float(),gap,marked)
    x["material"],x["initial"]=a,b
    return x,y


def loss_for(m,z,marked):
    def loss(net,idx):
        x,y=samples(m,z,idx,marked)
        return objective_parts(m,net,x,y,FULL).sum()
    return loss


def adapt_inputs(split,cap=None):
    z,stats=teacher(split,cap)
    z["origin"][:,4:]=32
    return z,stats


@torch.no_grad()
def audit_markers(m,z,model):
    strict()
    d=data("dev",0,16)
    c=plan(m,{key:d[key] for key in ("rate","ramp","axis","A")})
    reference=inputs(d,128)
    audit=[]
    for tag in ("gap","none"):
        view=observed_prefix(reference,tag)
        active=view[0]["first"]>128
        altered={k:v.clone() for k,v in reference[0].items()}
        altered["damage"][:,20 if tag=="gap" else 0:]=float("nan")
        masked=observed_prefix((altered,reference[1]),tag)
        assert torch.equal(masked[0]["damage"],view[0]["damage"])
        assert torch.equal(masked[0]["first"],reference[0]["first"])
        assert torch.equal(masked[0]["x"],reference[0]["x"])
        for marked in (True,False):
            idx=torch.arange(16,device=m.device)*8+(0 if tag=="gap" else 4)
            x,_=samples(m,z,idx,marked)
            mat=material_sequence(m,view[0],128)
            base=static_inputs(m,c,view[0],128)[0]
            if marked:
                flag=(torch.arange(8,device=m.device)>=(1 if tag=="gap" else 0))[None].expand(16,-1)
                mat,base=mark(mat,base,flag)
            assert torch.equal(mat[...,2:].half()[active],x["material"][...,2:].half()[active])
            assert torch.equal(base[:,:,2:6].half()[active],x["initial"][:,:,2:6].half()[active])
            net=SensorTransformer() if marked else FullTransformer("C")
            net.load_state_dict(model.state_dict())
            net=net.eval().requires_grad_(False).cuda()
            if marked:
                net.observation=tag
                token=net.encode_prefix(material_sequence(m,view[0],128))
                assert torch.equal(token,model.encode_prefix(mat))
            y=forecast(m,net,*view,128,limit=1.,stop=144)
            h=forecast(m,net,*masked,128,limit=1.,stop=144)
            assert exact(y,h)
            audit.append(dict(tag=tag,mark=marked,blocked=True,live=int(active.sum()),identity=True))
    return audit


def pilot(seed):
    m=prepare_mesh(C.Mesh())
    frozen=restore_old(seed)
    net=model(frozen)
    trainable=sum(v.numel() for v in net.parameters() if v.requires_grad)
    assert trainable==3776
    dev,_=adapt_inputs("dev",16)
    tests=audit_markers(m,dev,frozen)
    del dev
    precision()
    tr,stats=adapt_inputs("fit",64)
    g=torch.Generator(device=m.device).manual_seed(7332)
    batches=[(b,) for b in torch.randperm(512,device=m.device,generator=g).split(16)]
    trials={}
    for label in ("fill","mark"):
        fn=loss_for(m,tr,label=="mark")
        trials[label]=benchmark(lambda:model(frozen),fn,batches,LR,warm=8,reps=24)
        print(label,trials[label]["speedup"],trials[label]["selected"],flush=True)
    return dict(status="PASS",checks=tests,trainable=trainable,trials=trials,work_units=384*4,cache=stats)


def train(seed):
    pilot=read(R/"pilot/pilotMask_101.json")["result"]
    assert pilot["status"]=="PASS" and not (R/"lock.json").exists()
    precision()
    m=prepare_mesh(C.Mesh())
    t0=C.now()
    frozen=restore_old(seed)
    tr,fit_info=adapt_inputs("fit")
    dev,dev_info=adapt_inputs("dev")
    outputs=[]
    for name in (("mark","fill") if seed%2 else ("fill","mark")):
        tic=C.now()
        torch.manual_seed(84000+seed)
        g=torch.Generator(device=m.device).manual_seed(6500+seed)
        net=model(frozen)
        graph=pilot["trials"][name]["selected"]=="graph"
        fn=loss_for(m,tr,name=="mark")
        vf=loss_for(m,dev,name=="mark")
        step=Step(net,fn,(torch.arange(BS,device=m.device),),LR,graph=graph)
        chosen=0
        best=float("inf")
        trace=[]
        secs=0.
        for ep in range(EPOCHS):
            net.train()
            start=C.now()
            order=torch.randperm(4096,device=m.device,generator=g)
            values=torch.empty(4096//BS,device=m.device)
            for j,idx in enumerate(order.split(BS)):
                values[j]=step((idx,),(ep+j*BS/4096)/EPOCHS)
            secs+=C.now()-start
            net.eval()
            with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
                metric=float(torch.stack([vf(net,v) for v in torch.arange(512,device=m.device).split(BS)]).mean())
            avg=float(values.mean())
            assert np.isfinite(metric+avg)
            trace.append(dict(epoch=ep+1,train=avg,dev=metric,elapsed_s=C.now()-tic))
            if metric<best:
                chosen=ep+1
                best=metric
                snapshot=C.cpu_state(net)
            if ep in (0,3,7):
                print("FIT",seed,name,ep+1,round(avg,6),round(metric,6),flush=True)
        del step,net
        original=C.cpu_state(frozen)
        changed=[k for k,v in snapshot.items() if not torch.equal(original[k],v)]
        assert changed and all(k.startswith(("bond_time.","bonds.embed.")) for k in changed)
        dest=S/f"models/{name}_{seed}.pt"
        C.store(dest,snapshot)
        outputs.append(dict(name=name,weights=digest(dest),changed=changed,lr=LR,graph=graph,batch=BS,windows=4096*EPOCHS,
                            steps=4096*EPOCHS//BS,history=trace,best=best,chosen=chosen,seconds=C.now()-tic,train_s=secs))
        gc.collect()
    return dict(seed=seed,parent=digest(WS/f"models/refit_STE_{seed}.pt"),time=C.now()-t0,train_info=fit_info,dev=dev_info,
                work_units=2*4096*EPOCHS,models=outputs)
