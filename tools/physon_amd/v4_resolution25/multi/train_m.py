"""Twelve-epoch paired adaptations from the same trained binary lift."""
import gc
import time
from base_m import (SEEDS,WORK,ROOM,RECEIPT,setup,read,sha,write,torch,np,START)
from lift_m import TransferM,objective

BATCH = 32
EPOCHS = 12
LR = .00065


def inputs(split,nrows):
    rows = []
    for i in range(nrows):
        key = f"{split}_{i*64}"
        path = ROOM/(key+".pt")
        record = read(path.with_suffix(".json"))
        assert record["start"]==START[split]+i*64 and record["families"]==64
        assert record["seed"]==SEEDS[i%4] and record["sha"]==sha(path)
        rows.append(torch.load(path,map_location="cpu",weights_only=True))
    return {k:torch.cat([x[k] for x in rows],0).cuda() for k in rows[0]}


def load(seed,variant,device="cuda"):
    path = ROOM/f"{variant}_{seed}.pt"
    assert read(path.with_suffix(".json"))["sha"]==sha(path)
    net = TransferM(variant=="M")
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return net.to(device).eval().requires_grad_(False)


def fit(train,dev,seed,variant):
    from common import sync
    from trainer_step import Step
    n = len(train["features"])
    nv = len(dev["features"])
    assert n==1024 and nv==256
    torch.manual_seed(2025000+seed)
    model = TransferM(variant=="M")
    path = WORK/"private/weights"/f"lift_{seed}.pt"
    initial = sha(path)
    assert initial==read(WORK/"private/sealed/lock.json")["weights"][str(seed)]
    model.temporal.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    model.cuda()
    val = torch.arange(nv,device="cuda").split(BATCH)
    with torch.no_grad():
        init = float(torch.stack([objective(model,dev,i) for i in val]).mean())
    step = Step(model,lambda m,i:objective(m,train,i),(torch.arange(BATCH,device="cuda"),),LR,graph=False)
    generator = torch.Generator(device="cuda").manual_seed(925000+seed)
    curve = []
    best = float("inf")
    for epoch in range(EPOCHS):
        sync()
        start = time.monotonic()
        model.train()
        values = torch.empty(n//BATCH,device="cuda")
        for j,batch in enumerate(torch.randperm(n,generator=generator,device="cuda").split(BATCH)):
            values[j] = step((batch,),(epoch+j*BATCH/n)/EPOCHS)
        sync()
        seconds = time.monotonic()-start
        model.eval()
        with torch.no_grad():
            score = float(torch.stack([objective(model,dev,i) for i in val]).mean())
        if not np.isfinite(float(values.mean())+score):
            raise ValueError("invalid objective")
        curve.append(dict(epoch=epoch+1,dev=score,fit=float(values.mean()),seconds=seconds,rate=n/seconds))
        if score<best:
            best,chosen = score,epoch+1
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch in (0,5,11):
            print("EPOCH",seed,variant,curve[-1],flush=True)
    out = ROOM/f"{variant}_{seed}.pt"
    with out.open("xb") as f:
        torch.save(state,f)
    write(out.with_suffix(".json"),dict(seed=seed,variant=variant,sha=sha(out),parent=initial,initial=init,
          selected=chosen,best=best,lr=LR,training=n,development=nv,batch=BATCH,epochs=EPOCHS,
          parameters=sum(p.numel() for p in model.parameters()),curve=curve))


if __name__=="__main__":
    app = setup(101)
    from common import timed
    with timed("input"):
        tr,dev = inputs("fit",8),inputs("dev",2)
    for seed in SEEDS:
        for variant in ("M","V"):
            with timed("adapt",1024*EPOCHS,variant=variant,seed=seed,batch=BATCH):
                fit(tr,dev,seed,variant)
            gc.collect()
