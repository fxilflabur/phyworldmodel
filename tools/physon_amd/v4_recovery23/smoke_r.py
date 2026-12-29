"""CPU-only interface test on the cloud host, using non-evaluation packets and a random decoder."""
import torch
from frozen import runtime,solid

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    app=runtime(101,"cpu")
    from writeback import Recovery,inputs,predict
    from recover_r import shared_input,experiment,timeline
    from images_r import prior
    from timing23 import TimeHead
    from weights import trained
    model=Recovery().eval()
    config=dict(direct=(.5,.5),learned=(.5,.5))
    for panel in ("base","blank","notch"):
        shared=shared_input(app,"example",panel,800,1)
        visible=shared[0]
        z,w,obs=prior(app,visible)
        m,camera,p,packets=visible[4:]
        before=predict(model,obs)
        for bad in (packets[:3],packets[::-1],packets[:3]+[packets[2]]):
            try:
                inputs(m,camera,p,z,w,bad)
            except ValueError:
                continue
            raise AssertionError("Invalid sequence accepted")
        assert torch.equal(before,predict(model,inputs(m,camera,p,z,w,packets)))
        if panel=="notch":
            out,info=timeline(app,model,config,trained("breaks",101,device="cpu"),shared)
        else:
            out,info,_=experiment(app,model,config,shared)
        print("TEST",panel,info,len(out),flush=True)


if __name__=="__main__":
    main()
