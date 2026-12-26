"""Causal region histories in P2's projected servo integrator. Neither targets nor future observations enter forward()."""
from pathlib import Path
import os
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
P2=Path(os.environ.get("P2",HERE.parent/"v3_p2"))
P2SRC=P2/"src" if (P2/"src").is_dir() else P2
sys.path.insert(0,str(P2SRC))
from common import W,S,ROOT,SEEDS,H,ALPHA,BETA,DT,pack,read_json,save_json,digest
import coarse

Q=Path(os.environ.get("Q",S.parent/"amd_v03_p2_20261226"))
AP_DIR=Q/"models"
TEST_TIMES=(24,30,36,42,48)
ARMS=("AP","F","R","D","G","T")
SEAL=P2/"records/seal.json" if (P2/"records").exists() else HERE.parents[2]/"results/amd_v03_p2/seal.json"
DELTA=.1
C=96


class LastAttention(nn.Module):
    """Single pre-norm Transformer layer; the last query sees every and only preceding token and itself."""
    def __init__(self):
        super().__init__()
        choice=W/"protocol/attention.json"
        self.kernel=read_json(choice)["kernel"] if choice.is_file() else "sdpa"
        self.pre=nn.LayerNorm(C)
        self.q=nn.Linear(C,C)
        self.kv=nn.Linear(C,2*C)
        self.out=nn.Linear(C,C)
        self.post=nn.LayerNorm(C)
        self.ff=nn.Sequential(nn.Linear(C,192),nn.SiLU(),nn.Linear(192,C))

    def project(self,x):
        p=self.pre(x)
        return self.kv(p)

    def _finish(self,x,context):
        increment=self.out(context)
        return increment+self.ff(self.post(x+increment))

    def last(self,x,kv):
        # x is [regions,96], kv is [L,regions,192]; exact single final row of causal attention.
        l,n,_=kv.shape
        q=self.q(self.pre(x)).view(n,4,1,24)
        k,v=kv.view(l,n,2,4,24).permute(2,1,3,0,4).unbind(0)
        if self.kernel=="sdpa":
            a=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        elif self.kernel=="batched":
            keys,values=kv.view(l,n,2,4,24).permute(2,1,3,0,4).contiguous().view(2,n*4,l,24).unbind(0)
            scores=torch.bmm(q.reshape(n*4,1,24),keys.transpose(1,2))*(24**-.5)
            a=torch.bmm(scores.float().softmax(-1).to(values.dtype),values)
        elif self.kernel=="direct":
            keys,values=kv.view(l,n,2,4,24).unbind(2)
            scores=(q.view(n,4,24)*keys).sum(-1)*(24**-.5)
            weights=scores.float().softmax(0).to(values.dtype)
            a=(values*weights[...,None]).sum(0)
        else:
            raise ValueError(self.kernel)
        return self._finish(x,a.reshape(n,C))

    def full(self,x):
        l,n,_=x.shape
        q=self.q(self.pre(x)).view(l,n,4,24).permute(1,2,0,3)
        k,v=self.project(x).view(l,n,2,4,24).permute(2,1,3,0,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=True)
        return self._finish(x[-1],a[:,:,-1,:].reshape(n,C))


def adapter(kind):
    if kind in ("F","R","D"):
        n=152 if kind=="D" else 384
        return nn.Sequential(nn.Linear(C*(4 if kind=="D" else 1),n),nn.SiLU(),nn.Linear(n,C))
    if kind=="G":
        return nn.ModuleList([nn.GRU(C,104),nn.Linear(104,C)])
    if kind in ("T","Tnow"):
        return LastAttention()
    if kind=="AP":
        return nn.Identity()
    raise ValueError(kind)


def time_code():
    # Fixed relative-to-origin slot and observed/generated indicator. No absolute scene ID.
    lags=torch.arange(-15,16,dtype=torch.float32)[:,None]
    omega=torch.exp(-math.log(10000.)*torch.arange(0,C,2)/C)
    pos=torch.stack((torch.sin(lags*omega),torch.cos(lags*omega)),dim=-1).flatten(1)
    pos[:,-1]=torch.where(lags[:,0]>0,-1.,1.)
    return .1*pos[:,None,:]


class TemporalAP(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.base=coarse.GridDynamics()
        self.delta=adapter(kind)
        self.register_buffer("pe",time_code(),persistent=False)

    def forward(self,x,state,ext,*,bypass=False,intervene=False,full_attention=False,aux=True):
        # x: [B,L,100,50], oldest to latest. r, v, f are residual position, frame increment, internal correction.
        arm="AP" if bypass else self.kind
        b=x.size(0)
        if arm in ("AP","F","R","Tnow"):
            x=x[:,-1:]
        length=x.size(1)
        cur=x[:,-1].contiguous()
        summary,axis=cur[:,:,:32],cur[:,:,38:40]
        start=self.base.encode(cur)
        risk=self.base.risk(start).float().squeeze(-1) if aux else None
        r,v,f=state.chunk(3,-1)
        v0=v
        # Keep only generated *spatial* encodings; never feed the previous attention output into a new key.
        past=[]
        if length>1:
            older=self.base.encode(x[:,:-1].transpose(0,1).reshape(-1,100,50)).reshape(length-1,-1,C)
            older=older+self.pe[16-length:15].to(older.dtype)
            past=list(older.unbind(0))
        kv=[]
        if arm=="T" and past and not full_attention:
            kv=list(self.delta.project(older).unbind(0))
        preds=[]
        current=start
        for step in range(16):
            u=ext[:,step]
            if step==0 or arm not in ("AP","F"):
                z=current
                if arm!="AP":
                    token=current.reshape(-1,C)+self.pe[15+step].to(current.dtype)
                    past.append(token)
                    if arm in ("F","R"):
                        update=self.delta(token)
                    elif arm=="D":
                        diff=[token-past[max(0,len(past)-1-lag)] for lag in (1,4,15)]
                        update=self.delta(torch.cat([token]+diff,-1))
                    elif arm=="G":
                        # Reinitialize the GRU on the exact sliding window every step.
                        seq=torch.stack(past[-16:])
                        with torch.amp.autocast("cuda",enabled=False):
                            mem=self.delta[0](seq.float())[1][0]
                        update=self.delta[1](mem)
                    elif full_attention:
                        update=self.delta.full(torch.stack(past[-(1 if arm=="Tnow" else 16):]))
                    else:
                        kv.append(self.delta.project(token))
                        update=self.delta.last(token,torch.stack(kv[-(1 if arm=="Tnow" else 16):]))
                    z=z+DELTA*update.view(b,100,C).to(current.dtype)
                if intervene and step==0 and not bypass:
                    z=z.roll(1,1)
                ctx=self.base.local(z)
            dyn=torch.cat((r*55.,v*1500.,f*1300.,(v-v0)*1200.,u[:,None,:8].expand(-1,100,-1)),-1)
            change=self.base.force(torch.cat((ctx,dyn.to(ctx.dtype)),dim=-1))
            f=f+.0001*change.float()
            f=f-f.mean(1,keepdim=True)
            v=ALPHA*v+BETA*r+f
            r=r+v
            preds.append(torch.cat((r,v),dim=-1))
            if step<15 and arm not in ("AP","F"):
                features=torch.cat((summary,r*55.,v*1500.,f*1300.,axis,u[:,None,:].expand(-1,100,-1)),-1)
                current=self.base.encode(features)
        return torch.stack(preds,1),risk


def model(kind,seed,device="cuda",trained=False):
    torch.manual_seed(seed)
    net=TemporalAP(kind)
    if trained and kind!="AP":
        net.load_state_dict(pack(S/f"models/{kind}_{seed}.pt"))
    else:
        ap=AP_DIR/f"AP_{seed}.pt"
        assert digest(ap)==read_json(SEAL)["artifacts"][ap.name]
        net.base.load_state_dict(pack(ap))
    return net.to(device=device,memory_format=torch.channels_last)


def data_from(raw,device="cuda",indices=None):
    out={}
    for name in ("res","feat","axis","external"):
        x=raw[name]
        if indices is not None:
            x=x[indices]
        out[name]=x.to(device)
    out["offsets"]=torch.arange(1,17,device=device)
    out["lags"]=torch.arange(-15,1,device=device)
    return out


def old_data(split,device="cuda"):
    choices={"fit":slice(0,608),"dev":slice(716,793)}
    return data_from(pack(Q/"data/coarse.pt"),device,choices[split])


def batch_ids(n,device="cuda"):
    return (torch.arange(n,device=device).repeat_interleave(5),
            torch.tensor(TEST_TIMES,device=device).repeat(n))


def features(data,i,t,arm,control="full",shuffle=None):
    # All response indexing is at or before t. Only the announced control program extends past t.
    lags=data["lags"] if arm in ("D","G","T") and control!="truncate" else data["lags"][-1:]
    k=t[:,None]+lags
    ii=i[:,None]
    a=data["res"]
    r=a[ii,k]
    prev=a[ii,k-1]
    v=r-prev
    f=v-ALPHA*(prev-a[ii,k-2])-BETA*prev
    state=torch.cat((r[:,-1],v[:,-1],f[:,-1]),dim=-1)
    past=torch.cat((data["feat"][ii,k],r*55.,v*1500.,f*1300.),-1)
    if control=="shuffle" and k.size(1)>1:
        order=shuffle[:,:,None,None].expand(-1,-1,100,38)
        past=torch.cat((past[:,:-1].gather(1,order),past[:,-1:]),1)
    elif control=="clock" and k.size(1)>1:
        past=torch.cat((torch.zeros_like(past[:,:-1]),past[:,-1:]),1)
    axis=data["axis"][i,None].expand(-1,k.size(1),-1,-1)/20.
    observed=data["external"][ii,k][:,:,None,:].expand(-1,-1,100,-1)
    x=torch.cat((past,axis,observed),-1)
    return x,state,data["external"][ii,t[:,None]+data["offsets"]]


def targets(data,i,t):
    return coarse.truth_at(data,i,t,16)


def objective(data):
    # Same P2 loss, including the auxiliary origin-only risk target.
    k=data["offsets"].float().view(1,-1,1,1)
    scale=torch.cat(((25000/k**1.65).expand(-1,-1,-1,2),(16000/k**.84).expand(-1,-1,-1,2)),-1)
    def loss(net,ids):
        i,t=ids//30,ids%30+19
        args=features(data,i,t,net.kind)
        pred,risk=net(*args)
        err=(pred-targets(data,i,t))*scale
        y=((data["feat"][i,t+4,:,10]-data["feat"][i,t,:,10])/8).clamp(0.,1.)
        return (torch.sqrt(1+err.square())-1).mean()+.3*F.binary_cross_entropy_with_logits(risk,y)
    return loss
