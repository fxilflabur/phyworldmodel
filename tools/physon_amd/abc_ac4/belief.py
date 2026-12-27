"""C4: gauged attention over a fixed prior, a shared material state and per-command Transformer queries.
No private specimen or dynamics module is imported. Inference accepts only public geometry and requested gauges.
"""
import torch
from torch import nn
from torch.nn import functional as F
from perception import Block,World,instruments,sensors,features,PATHS
from grip import COMMANDS,public_key,geometries
from trial import W,LINE,S,digest,inherited,RECORD,read
from atlas import proposals,COUNT,load_atlas,hashes
from parent import EXPECTED

DIM=64
CUTS=50
GRID=torch.linspace(.51,1.49,CUTS)
SCALE=(.060,.16,2.,.05)


def action_descriptors():
    a=[]
    for i,(band,amp) in enumerate(COMMANDS):
        j=i%4
        row=[float(k==band) for k in range(4)]+[amp/.05]
        if i<16:row+=[0.,0.,0.]
        else:row+=[(.13,.24,.18,.095)[j],(-.13,.075,.11,-.065)[j],(-.26,-.14,.16,-.07)[j]]
        a.append(row)
    return torch.tensor(a)


def public_inputs(g,signals,width):
    # The geometry index is used to fetch nominal physics only. It is never a neural feature.
    expanded,readings=features(g,width,signals)
    return expanded,readings,public_key(g).repeat_interleave(len(PATHS))


def empirical_cdf(data,cuts):
    return (data[...,None]<=cuts).float()


class Material(nn.Module):
    def __init__(self):
        super().__init__()
        p=proposals("cpu")
        self.register_buffer("prior",p,persistent=False)
        self.register_buffer("cuts",GRID.clone(),persistent=False)
        self.register_buffer("codebook",empirical_cdf(p,GRID).flatten(1),persistent=False)
        normalized=(p-1.)/.20
        self.register_buffer("keys",torch.cat([normalized,normalized.square()-.5,
                                              normalized[:,:,0:1]*normalized[:,:,1:]],2).flatten(1),persistent=False)
        self.geometry=nn.Linear(4,DIM)
        self.signal=nn.Linear(22,DIM)
        self.time=nn.Parameter(.15*torch.randn(2,DIM))
        self.region=nn.Parameter(.25*torch.randn(4,DIM))
        self.state=nn.Sequential(Block(DIM),Block(DIM),Block(DIM),nn.LayerNorm(DIM))
        self.quality=nn.Linear(DIM,3)
        self.query=nn.Linear(DIM,5)
        self.geometry_response=nn.Linear(4,DIM)
        self.command=nn.Linear(8,DIM)
        self.anchor=nn.Linear(32,DIM)
        self.parameter=nn.Linear(4,DIM)
        self.outcome=nn.Sequential(Block(DIM),Block(DIM),nn.LayerNorm(DIM))
        self.correction=nn.Linear(DIM,16)
        self.register_buffer("controls",action_descriptors(),persistent=False)
        self.register_buffer("scale",torch.tensor(SCALE),persistent=False)
        for layer in (self.correction,self.quality,self.query):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def posterior(self,geo,s,analytic=False):
        n=len(geo)
        # Estimates of apparent stiffness and relative regional gauge sensitivity are public transforms.
        observed=s[:,:,10]/4.
        weight=s[:,:,6:10]
        available=(s[:,:,:6].sum(-1)>.5).float()
        if analytic:
            latent=None
            offset=0.;bandwidth=.028;precision=1.;compat=0.
        else:
            x=torch.cat([self.geometry(geo)[:,None],self.signal(s)+self.time,self.region[None].expand(n,-1,-1)],1)
            hidden=self.state(x)
            latent=hidden[:,3:]
            bias,logwidth,gate=self.quality(hidden[:,1:3]).float().unbind(-1)
            offset=.018*bias.tanh()
            bandwidth=.009+.038*logwidth.sigmoid()
            precision=.8+.40*gate.sigmoid()
            compat=.24*self.query(latent).float().tanh().flatten(1)@self.keys.T
        # The distance bias is physical. Each attention row normalizes across whole material hypotheses.
        with torch.amp.autocast("cuda",enabled=False):
            gauge=weight.float()@(self.prior[:,:,0]-1.).T
            residual=gauge-(observed+offset)[...,None]
            inv=available*precision/(bandwidth**2)
            logits=compat-.5*(residual.square()*inv[:,:,None]).sum(1)
            alpha=logits.softmax(1)
            raw=alpha@self.prior.flatten(1)
            std=(alpha@self.prior.flatten(1).square()-raw.square()).clamp_min(1.e-7).sqrt()
            cdf=(alpha@self.codebook).view(n,4,2,-1)
        return alpha,raw.view(n,4,2),std.view(n,4,2),cdf,latent

    def forecast(self,geo,dynamic,tape,uncertain=True,corrected=True):
        w,avg,std,cdf,latent=dynamic
        n=len(avg);count=tape.shape[1]
        with torch.amp.autocast("cuda",enabled=False):
            physics=tape.flatten(1).float()
            expected=(w@physics).view(n,count,4,4)
            sigma=((w@physics.square()).view_as(expected)-expected.square()).clamp_min(1.e-8).sqrt()
        if not corrected:return expected,expected,sigma
        if not uncertain:std=torch.zeros_like(std);sigma=torch.zeros_like(sigma)
        desc=torch.cat([expected/self.scale,sigma/self.scale],-1).flatten(2)
        cmd=self.command(self.controls[:count])+self.anchor(desc)
        mat=latent+self.parameter(torch.cat(((avg-1.)/.2,std/.2),2))
        h=self.outcome(torch.cat([self.geometry_response(geo)[:,None],mat,cmd],1))[:,5:]
        shift=.45*self.correction(h).float().view(n,count,4,4).tanh()*self.scale
        return expected+shift,expected,sigma


def load_model(label,seed,files,local=False):
    folder=S/"models" if LINE=="c" or local else W.parents[1]/"inherited"
    name=f"{label}_{seed}.pt"
    assert digest(folder/name)==files[name],name
    data=torch.load(folder/name,map_location="cpu",weights_only=True)
    m=Material() if label in ("posterior","point") else World()
    m.load_state_dict(data["state"],strict=True)
    return m.eval().requires_grad_(False).cuda()


def old(seed):
    name=f"world_{seed}.pt"
    path=W.parents[1]/"inherited"/name
    assert digest(path)==EXPECTED[name]
    w=World()
    w.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
    return w.eval().requires_grad_(False).cuda()


def parts(indices,batch):
    # Partition only by public specimen configuration. No hidden label enters row ordering.
    for k in torch.unique(indices).tolist():
        ids=(indices==k).nonzero().flatten()
        for x in ids.split(batch):
            yield k,x


@torch.no_grad()
def estimate(model,tape,geo,sensors,key,mode="posterior",actions=32,chunk=512):
    out={}
    n=len(geo)
    for i,ix in parts(key,chunk):
        g=geo[ix];s=sensors[ix];size=len(ix)
        if size<chunk:
            g=F.pad(g,(0,0,0,chunk-size));s=F.pad(s,(0,0,0,0,0,chunk-size))
        v=model.posterior(g,s,mode=="kernel")
        pred,anchor,std=model.forecast(g,v,tape[i,:,:actions],mode=="posterior",mode!="kernel")
        pred[...,2:]=pred[...,2:].clamp_min(0.)
        arrays=dict(w=v[0],mean=v[1],std=v[2],cdf=v[3],y=pred,base=anchor,spread=std)
        for name,t in arrays.items():
            if name not in out:out[name]=t.new_empty(n,*t.shape[1:])
            out[name][ix]=t[:size]
    return out


@torch.no_grad()
def infer(model,tape,g,signals,width,mode="posterior",actions=32):
    inputs=public_inputs(g,signals,width)
    result=estimate(model,tape,*inputs,mode,actions)
    return {k:v.view(len(g),len(PATHS),*v.shape[1:]) for k,v in result.items()}
