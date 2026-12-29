"""Calibration on the reserved last half, then optically independent debug and stress tests."""
import torch
from common import timed,ROOT,RECEIPT,runtime,write,SEEDS
from weights import trained


@torch.no_grad()
def main():
    with timed("load"):
        app=runtime()
        from train import dataset
        from scoring21 import calibrate
        from events21 import Detector,predictor
        from assess21 import experiment
        models=[trained("events",s) for s in SEEDS]
        d,n=dataset(ROOT/"private/motion-cal","cal","tune")
    with timed("selection",n*len(models)):
        policy=calibrate(d,models)
        print("CAL21",policy,flush=True)
        write(RECEIPT/"events.json",policy)
    with timed("causal",16):
        x=d["signal"][:16].float()
        model=models[0]
        base=model(x)
        errors=[]
        for j in range(1,8):
            v=x.clone()
            v[:,j:]=torch.randn_like(v[:,j:])*55.
            y=model(v)
            for a,b in zip(base,y):
                assert torch.equal(a[:,:j],b[:,:j])
            short=model(x[:,:j].contiguous())
            errors.append(max(float((a[:,:j]-b).abs().max()) for a,b in zip(base,short)))
        assert max(errors)<=1.e-4
        stream=Detector(model,policy["events"][0])
        for t in (20,8,8,44):
            accepted=t==8 and not stream.rows
            try:
                stream.push(t,x[:,0])
            except ValueError:
                assert not accepted
            else:
                assert accepted
        assert len(stream.rows)==1
        write(RECEIPT/"causal.json",dict(future_changes=7,output_tensors=2,exact=True,shorter_errors=errors,
                                        rejected_out_of_order=3))
    for j,panel in enumerate(("base","blank","glitch","occluded","noise","ood","late")):
        with timed("test_"+panel,64):
            values,meta,_=experiment(app,models[0],policy,panel,"stressdev",j*8,8,ablate=True)
            avg={k:v.mean(0).tolist() for k,v in values.items()}
            print("DEV21",panel,avg["events_hit2"][2],avg["explicit_hit2"][2],
                  avg["events_any"][0],avg["stream_position"][2],avg["old_position"][2],flush=True)
            write(RECEIPT/f"dev_{panel}.json",dict(meta=meta,avg=avg))


if __name__=="__main__":
    main()
