"""One optical setting per method, fixed across seeds and downstream tasks."""
import torch,sys,numpy as np
from frozen import WORK,ROOT,RECEIPT,SEEDS,runtime,read,write,timed,sha


def load_model(seed,hashes=None,device="cuda"):
    from writeback import Recovery
    f=WORK/f"recovery_{seed}.pt"
    expected=hashes[f.name] if hashes else read(ROOT/"records/r_train"/f"fit_{seed}.json")["sha"]
    assert sha(f)==expected
    model=Recovery()
    model.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def tune():
    primary=runtime()
    from memory22 import clone_state
    from writeback import predict
    from images_r import prior
    from recover_r import shared_input,controlled,experiment,timeline
    from run22 import scores
    from weights import trained
    settings=[(x,v) for x in (0.,.35,.70,1.,1.25) for v in (0.,.35,.70,1.)]
    seeds=(101,103,105,107)
    panels=("base","short","medium","square")
    tables={k:[] for k in ("direct","learned")}
    for j,(panel,seed) in enumerate(zip(panels,seeds)):
        app=primary if j==0 else runtime(seed)
        model=load_model(seed)
        with timed("tune",64*(len(settings)*2),panel=panel,seed=seed):
            shown,ref=shared_input(app,"tune",panel,j*32,32)
            est,w,data=prior(app,shown)
            state=clone_state(w)
            for key,net in (("direct",None),("learned",model)):
                delta=predict(net,data)
                rec=[]
                for gain in settings:
                    y,_=controlled(app,shown,state,est,delta,gain)
                    metrics=scores(shown[4],y,ref)
                    rec.append([float(metrics[k].double().mean()) for k in ("position","velocity","last")])
                tables[key].append(rec)
                print("TUNE",key,panel,settings[int(np.argmin(np.array(rec)[:,0]))],np.round(np.array(rec)[:,0],6).tolist(),flush=True)
    result={}
    for k,values in tables.items():
        loc=np.array(values)[:,:,0]
        score=(loc/loc[:,:1]).mean(0)
        result[k]=settings[int(score.argmin())]
    write(RECEIPT/"chosen.json",dict(option=result,settings=settings,panels=panels,seeds=seeds,tables=tables))
    print("CHOSEN",result,flush=True)
    demo=load_model(101)
    for k in ("base","long","joint","blank","notch"):
        with timed("controls",32,panel=k):
            shared=shared_input(primary,"example",k,0,16)
            if k=="notch":
                q,info=timeline(primary,demo,result,trained("breaks",101),shared)
            else:
                q,info,_=experiment(primary,demo,result,shared)
            avg={k:float(v.mean()) for k,v in q.items()}
            print("SMOKE",k,{k:v for k,v in avg.items() if "position" in k},flush=True)
            write(RECEIPT/f"check_{k}.json",dict(summary=avg,info=info))


if __name__=="__main__":
    tune()
