"""Causal comparison conditional on the SAME FT18R first detector, on new paired families."""
import sys,torch
import numpy as np
from common import timed,ROOT,RECEIPT,runtime,write,SEEDS,estimate,numpy
from weights import trained


def paired(hits,times,signal,return_first=False):
    from stream21 import candidates
    from scoring21 import matches
    from volume13 import DATES
    first,_,_=candidates(signal)
    q=matches(first|hits,times)
    second=matches(hits,times)
    dates=times.new_tensor(DATES)
    before=(first&(dates<times[:,1:2])).any(-1)
    q.update(second=second["hit2"]*before.float(),repeat=hits.any(-1).float())
    return q


def choose(signal,times,score):
    from stream21 import emit,candidates
    # Repeat false alarm cap applies equally to neural and explicit alternatives.
    # The first detector is independent of this threshold. No score timing is optimized at test.
    # Tune on doubles and first-only controls. Late-only controls remain visible for audit.
    first,ready,_=candidates(signal)
    selected=score[ready].double().cpu().numpy()
    grid=np.unique(np.r_[np.quantile(selected,np.linspace(0,1,801)),selected.max()+.01])
    rows=[]
    for t in torch.as_tensor(grid,device=score.device,dtype=torch.float32).split(64):
        _,repeat=emit(signal,score[None],t[:,None,None])
        q=paired(repeat,times,signal)
        rec=q["second"][:,2::4].mean(1)
        both=q["both"][:,2::4].mean(1)
        extra=q["repeat"][:,1::4].mean(1)
        late=q["repeat"][:,3::4].mean(1)
        scoreval=rec+.2*both-.12*(extra+late)
        objective=scoreval-5.*((extra>.05)|(late>.05))
        rows.append(torch.stack((t,objective,rec,both,extra,late),1))
    rows=torch.cat(rows,0)
    return rows[rows[:,1].argmax()].tolist()


@torch.no_grad()
def calibrate(d,models):
    from stream21 import rule_scores,probability
    rows=[]
    for model in models:
        rows.append(torch.cat([probability(model(v.float())[0]) for v in d["signal"].split(64)]))
    signal=d["signal"].float()
    t=d["times"]
    trials={name:choose(signal,t,score) for name,score in rule_scores(signal).items()}
    rule=max(trials,key=lambda k:trials[k][1])
    # Only two feature indices are used by the common first detector and availability mask.
    valid=signal[:,:,:6,:].clone()
    valid[:,:,:,18]=((signal[...,18]>0).sum(-1)>=6)[:,:,None].float()
    learned=choose(valid.repeat(len(models),1,1,1),t.repeat(len(models),1),torch.cat(rows))
    out=dict(fields=["threshold","value","second_recall","both","repeat_first_only","repeat_late_only"],
             rules=trials,explicit=rule,learned=learned,gain=.5)
    return out


@torch.no_grad()
def experiment(app,net,v1,config,policy,panel,split,start,n,keep_example=False,shared=None):
    from motion_data import recorded,repeats
    from stream21 import previous_stream,latest,Live,emit,rule_scores,probability,candidates
    from scoring21 import matches
    from events21 import predictor,alarms,available
    from assess21 import motion
    m,rig,p,survey,times,truth,images=recorded(app,split,panel,start,n) if shared is None else shared
    _,z=estimate(app,m,rig,p,survey)
    p,z=repeats(p,4),repeats(z,4)
    old=previous_stream(app,m,rig,p,z)
    live=Live(app,m,rig,p,z,net,policy["learned"][0],policy["gain"])
    rows=[]
    for packet in images:
        old.frame(packet)
        rows.append(latest(old))
        live.push(packet)
    nominal=old.dry.finish()
    base=old.finish()
    y,audit,updated=live.finish()
    observed=torch.stack(rows,1)
    first,ready,_=candidates(observed)
    old_raw=observed[...,35:70]
    v1scores=predictor(v1(old_raw)[0])
    v1fires=alarms(v1scores,available(old_raw),config["events"][0])
    before=~(audit[:,:,1].cumsum(1)>0)
    assert torch.equal(observed[before],updated[before])
    name=policy["explicit"]
    analytic=rule_scores(observed)[name]
    _,rule=emit(observed,analytic,policy["rules"][name][0])
    new=audit[:,:,1].bool()
    assert not (new&~ready).any()
    assert torch.equal(first|new,audit[:,:,0].bool())
    assert (new.long().sum(1)<=1).all()
    assert (rule.long().sum(1)<=1).all()
    if panel=="blank":
        assert not (first|rule|new|v1fires).any()
        assert torch.equal(base["x"],nominal["x"]) and torch.equal(y["x"],base["x"])
    unchanged=~new.any(1)
    assert torch.equal(y["x"][unchanged],base["x"][unchanged])
    metrics={}
    for key,repeat in (("explicit",rule),("learned",new)):
        q=paired(repeat,times,observed)
        metrics.update({key+"_"+k:numpy(v) for k,v in q.items()})
    for key,alarms_ in (("first",first),("v1",v1fires)):
        q=matches(alarms_,times)
        metrics.update({key+"_"+k:numpy(v) for k,v in q.items()})
    for key,path in (("dry",nominal),("old",base),("stream",y)):
        metrics.update({key+"_"+k:numpy(v) for k,v in motion(m,path,truth).items()})
    metrics={k:v.reshape(-1,4) for k,v in metrics.items()}
    err=max(float(r["residual"].max()) for r in (truth,nominal,base,y))
    info=dict(b=len(p["x"]),max_residual=err,second_writes=int(new.sum()),exact_unmodified=int(unchanged.sum()),paths=5)
    return metrics,info,(m,truth,nominal,base,y,times,first,rule,new,audit,observed,images) if keep_example else None


@torch.no_grad()
def select():
    with timed("input"):
        app=runtime()
        from train import dataset
        from stream21 import Live,probability,emit
        d,n=dataset(ROOT/"private/repeat-cal","cal","tune")
        models=[trained("repeat",s) for s in SEEDS]
        v1=trained("events",101)
        from common import read
        config=read(ROOT/"records/controls21/events.json")
    with timed("choose",n*8):
        policy=calibrate(d,models)
        write(RECEIPT/"repeat.json",policy)
        print("SELECTION",policy,flush=True)
    x=d["signal"][:32].float()
    model=models[0]
    z=model(x)
    errors=[]
    for j in range(1,8):
        variant=x.clone()
        variant[:,j:]=torch.randn_like(variant[:,j:])*50.
        full=model(variant)
        assert all(torch.equal(a[:,:j],b[:,:j]) for a,b in zip(full,z))
        short=model(x[:,:j].contiguous())
        errors.append(max(float((a[:,:j]-b).abs().max()) for a,b in zip(z,short)))
    assert max(errors)<1.e-4
    write(RECEIPT/"causal.json",dict(exact_poison=True,truncated=errors))
    for j,panel in enumerate(("base","blank","glitch","occluded","noise","ood","late")):
        with timed("controls_"+panel,64):
            d,info,_=experiment(app,model,v1,config,policy,panel,"stressdev",128+j*8,8)
            q={k:v.mean(0).tolist() for k,v in d.items()}
            write(RECEIPT/f"dev_{panel}.json",dict(avg=q,info=info))
            print("RECHECK",panel,q["learned_second"][2],q["explicit_second"][2],q["learned_repeat"][1],
                  q["stream_position"][2],q["old_position"][2],flush=True)


if __name__=="__main__":
    select()
