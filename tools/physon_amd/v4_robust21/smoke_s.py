"""No test inputs. Check CPU access, protected views, frame order and exact zero shift."""
import torch
from parent_s import runtime,ROOT,read


@torch.no_grad()
def run():
    app=runtime(101,"cpu")
    from sense_s import capture
    from guard_s import align
    from compare_s import evaluate
    from weights import trained
    net=trained("repeat",101,device="cpu")
    cfg=read(ROOT/"records/controls_repeat/repeat.json")
    for name in ("glitch","random","blank"):
        supplied=capture(app,"example",name,900,1)
        im=supplied[0][-1][0]
        out=align(im,torch.zeros((len(im.z),3,2),dtype=torch.long))
        assert torch.equal(im.z,out.z) and torch.equal(im.rgb,out.rgb)
        config=dict(gain=.5,option=[cfg["learned"][0],.5,0.],guard=["register",1.25])
        arrays,meta=evaluate(app,net,net,config,supplied)
        print(name,meta["max_residual"],arrays["flagged"].sum(),arrays["correct"].sum(),arrays["new_any"][:,0])


if __name__=="__main__":
    run()
