"""Four equal-impulse branches. Nothing after the current time is read by the network."""
import torch, math
import mechanics as M

CODES=("LL","LR","RL","RR")


def compose(m,c,p,at,first,second,clamp,split,offset=0):
    n=len(c["axis"])
    device=m.device
    ids=torch.arange(n,device=device)+offset
    def binary(a):
        if torch.is_tensor(a):return a
        return torch.full((n,),bool(a),device=device)
    h=M.drive(m,c,p,at)
    h["mask"]=torch.where(binary(clamp)[:,None,None],m.border,torch.ones_like(m.border)).float()
    for name,code in (("patch",first),("second",second)):
        h[name]=torch.where(binary(code)[:,None],p["r"],p["l"])[...,None]
    onset=48
    if split=="place":onset=28
    if split=="width":onset=60
    pulse=h["push"]
    h["pulse2"]=torch.cat((torch.zeros_like(pulse[:,:onset]),pulse[:,:-onset]),1)
    h["onset"]=onset
    # Age-weighted exponential filters use strictly earlier control samples.
    factor=torch.exp(torch.arange(128,device=device).float()/28.)[None,:,None]
    for j,key in enumerate(("history1","history2")):
        x=(pulse,h["pulse2"])[j]
        lag=torch.cat((torch.zeros_like(x[:,:1]),x[:,:-1]),1)
        h[key]=(lag*factor).cumsum(1)/factor*.25
    # A smooth unloading and reloading episode follows the second pulse.
    step=torch.arange(1,129,device=device)
    begin,end=(84,124) if split!="width" else (88,116)
    taper=((step-begin)/(end-begin)).clamp(0.,1.).float()
    depth=.42 if split!="width" else .65
    h["eps"]=h["eps"]*(1.-depth*torch.sin(math.pi*taper).square())
    assert torch.allclose(h["pulse2"].sum(1),pulse.sum(1),atol=1e-6)
    return h


def training(m,c,p,at,split,start):
    index=torch.arange(len(c["axis"]),device=m.device)+start
    background=((index//4+int(at==128))%2==0)
    first=((index//8+int(at==128))%2==0)
    return [compose(m,c,p,at,first,b,background,split,start) for b in (False,True)]
