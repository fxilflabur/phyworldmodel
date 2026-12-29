"""Freeze the short adaptations before any evaluation sample exists."""
import datetime
import json
import sys

from base_m import (np,torch,HERE,ROOM,RECEIPT,SEEDS,START,WORK,ROOT24,CODE24,
                    setup,scene,infer_state,configuration,read,write,sha,numpy,LOCK24,LOCK25)
from train_m import load
from state_m import sidecar,restore,lift_state

ARMS = "BCMVE"
PANELS = {"trio":64,"long":64}
OUT = ROOM/"test"


def inventory():
    meta = configuration()
    files = read(HERE/"multi.json")
    assert all(sha(HERE/k)==v for k,v in files.items())
    assert set(files)|{"multi.json"}=={p.name for p in HERE.iterdir() if p.is_file()}
    seeds = {}
    for seed in SEEDS:
        group = {}
        ckpt = ROOT24/"private"/f"set_{seed}.pt"
        assert sha(ckpt)==meta["weights"][ckpt.name]
        group["set"] = meta["weights"][ckpt.name]
        for key in ("M","V"):
            path = ROOM/f"{key}_{seed}.pt"
            row = read(path.with_suffix(".json"))
            assert sha(path)==row["sha"] and row["seed"]==seed and row["variant"]==key
            group[key] = row["sha"]
            group["lift"] = row["parent"]
        seeds[str(seed)] = group
    for tag in ("mbench","mcollect","madapt"):
        assert (WORK/"records"/tag/"rc").read_text().strip()=="0"
    data = {p.stem:read(p)["sha"] for split in ("fit","dev") for p in ROOM.glob(split+"_*.json")}
    assert len(data)==10
    return dict(sources=files,parents=[LOCK24,LOCK25],source24=sha(CODE24/"manifest.json"),weights=seeds,
                starts=START,arms=ARMS,families=PANELS,data=data,seeds=list(SEEDS),bootstrap=[2026122955,50000])


def lock():
    record = inventory()
    record["created"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    OUT.mkdir()
    write(OUT/"lock.json",record)
    print("LOCK",sha(OUT/"lock.json"))


def verify(digest):
    assert sha(OUT/"lock.json")==digest and digest
    prev = read(OUT/"lock.json")
    del prev["created"]
    assert inventory()==prev


def compare(g,w,est,other,prior,order,a,b):
    from world24 import move_mass
    mx = lambda q:q.abs().flatten(1).amax(1)
    return dict(composition=mx(move_mass(est["prob"],order)-prior["prob"]),gaps=mx(est["gaps"]-prior["gaps"]),
                hard=(est["absent"]!=prior["absent"]).sum(1),prefix=mx(w.x-other.x),
                old_change=(w.first!=other.first).sum(1),position=mx(a[0]["x"]-b[0]["x"]),
                free=mx(a[1]["x"]-b[1]["x"]),velocity=mx(a[0]["v"]-b[0]["v"]),
                loaded_first=(a[0]["first"]!=b[0]["first"]).sum(1),
                free_first=(a[1]["first"]!=b[1]["first"]).sum(1))


def restored_demo(ctx,net,key,g,p,est,w,actual):
    from common import save,load
    from checkpoint24 import encode
    from memory22 import clone_state
    from score25 import actions,run
    state = encode(ctx[0],g.old,p,est,clone_state(w))
    h = sidecar(state,w,net)
    save(RECEIPT/(key+"_state.npz"),state)
    save(RECEIPT/(key+"_history.npz"),h)
    row = load(RECEIPT/(key+"_state.npz"))
    extra = load(RECEIPT/(key+"_history.npz"))
    g2,p2,q2,w2 = restore(ctx[0],net,row,extra)
    z,ledger = lift_state(net,g2,p2,q2,w2)
    repeat = run(g2,z,actions(g2,p2))
    checks = [torch.equal(a[k],b[k]) for a,b in zip(actual,repeat) for k in a]
    if not all(checks):
        raise RuntimeError("restored branch differs")
    save(RECEIPT/(key+"_future.npz"),dict(x=actual[0]["x"],v=actual[0]["v"],first=actual[0]["first"],
         free=actual[1]["x"],state_x=z.x,state_v=z.v,history=z.first,parent=g2.parent,mass=z.mass))
    extra["v"][0,0,0,0] += .01
    try:
        restore(ctx[0],net,row,extra)
    except ValueError:
        pass
    else:
        raise RuntimeError("tampered history accepted")
    return dict(equal=len(checks),tamper_rejected=True,bytes=int(h["v"].nbytes+h["x"].nbytes),
                points=g.old.bound,after=g.bound,per_specimen=int(h["v"].nbytes+h["x"].nbytes)//len(w.x))


@torch.no_grad()
def test(models,mode,show=False):
    from common import save,timed
    from refine22 import refine
    from transfer25 import lift,replay
    from world24 import relabel,Mixture
    from score25 import actions,run,score
    units = 2 if show else PANELS[mode]
    split = "show" if show else "test"
    key = split+"_"+mode
    with timed("reference",2*units,key=key):
        g,rig,p,images,perm,truth = scene(models[0][0],split,mode,0,units)
        # Same permutation on both twins permits nominal-survey reuse.
        order = perm[::2].repeat_interleave(2,0)
        swapped = relabel(p,order)
        ctrl = actions(g,p)
        ref = run(g,truth,ctrl)
    values = {}
    comparisons = {}
    residual = 0.
    restart = None
    for ctx,net,ablation in models[:1 if show else len(models)]:
        seed = ctx[0].seed
        with timed("inverse_prefix",2*units,key=key,seed=seed):
            est,w,short = infer_state(ctx,g,rig,p,images)
        with timed("rollouts",2*units,key=key,seed=seed):
            for arm in ARMS:
                if arm=="B":
                    z,ledger = lift(g,w)
                elif arm=="C":
                    z,ledger = lift(g,w,replay(g,short))
                elif arm in "MV":
                    z,ledger = lift_state(net if arm=="M" else ablation,g,p,est,w)
                else:
                    z,_ = refine(g,Mixture(g.old,p,ctx[0].physics,est["prob"],est["absent"]))
                    z.advance(80)
                    ledger = None
                output = run(g,z,ctrl)
                q,r = score(g,w,ledger,z,truth,output,ref)
                residual = max(residual,r)
                for field,v in q.items():
                    values.setdefault(arm+"_"+field,[]).append(v)
                if arm=="M":
                    actual = output
                    if show:
                        restart = restored_demo(ctx,net,key,g,p,est,w,actual)
                del output
        with timed("relabel",2*units,key=key,seed=seed):
            alternate,other,_ = infer_state(ctx,g,rig,swapped,images)
            z,_ = lift_state(net,g,swapped,alternate,other)
            changed = run(g,z,actions(g,swapped))
            for x in changed:
                residual = max(residual,float(x["residual"].max()))
            changes = compare(g,w,est,other,alternate,order,actual,changed)
            for k,v in changes.items():
                comparisons.setdefault(k,[]).append(v)
            del actual,changed
    with timed("export",2*units,key=key):
        data = {k:numpy(torch.stack(u)) for k,u in values.items()}
        data.update({"perm_"+k:numpy(torch.stack(u)) for k,u in comparisons.items()})
        folder = RECEIPT if show else OUT
        path = folder/(key+".npz")
        save(path,data)
        record = dict(mode=mode,split=split,start=START[split],families=units,arms=ARMS,
                      seeds=[101] if show else list(SEEDS),sha=sha(path),restart=restart,residual=residual,
                      maxdiff={k:float(data["perm_"+k].max()) for k in comparisons},faults=0)
        write(folder/(key+".json"),record)
        print("DONE",key,record,{k:float(data[k+"_position"].mean()) for k in ARMS},flush=True)


if __name__=="__main__":
    if sys.argv[1]=="lock":
        lock()
    elif sys.argv[1] in ("show","test"):
        verify(sys.argv[2])
        demos = sys.argv[1]=="show"
        models = [(setup(s),load(s,"M"),load(s,"V")) for s in (SEEDS[:1] if demos else SEEDS)]
        for item in (("trio","quad","long") if demos else ("trio","long")):
            test(models,item,demos)
    else:
        raise ValueError("expected lock, show or test")
