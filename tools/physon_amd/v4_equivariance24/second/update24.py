"""A second, set-equivariant inverse Transformer. Reuse existing exposures, never probe the test object again."""
import torch
from torch import nn
from transformer4 import Temporal,Residual
from interior19 import Exchange,layout
from network24 import SetAttention,normalized,reduce_terms
from signals24 import basis
from env24 import ROOT,read,sha


class Revision(nn.Module):
    def __init__(self):
        super().__init__()
        self.node=Temporal(12,48,4)
        self.edge=Temporal(9,32,4)
        self.mat=Temporal(6,32,4)
        self.encode=nn.Linear(48+12+18+7,64)
        self.local1=Exchange()
        self.local2=Exchange()
        self.propose=nn.Linear(64+32+6+8,64)
        self.compare=SetAttention(64)
        self.consistency=Exchange()
        self.adjust=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))
        self.fuse=nn.Linear(64,64)
        self.bond=nn.Linear(128+32+9+24+5,64)
        self.query=Exchange()
        self.risk=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))
        for h in (self.adjust,self.risk):
            nn.init.normal_(h[-1].weight,std=.001)
            nn.init.zeros_(h[-1].bias)

    def forward(self,q,g,table,mask,node,typed,link,geo,links):
        b,n,k=q.shape
        exact=not self.training
        # Static local confidence and material descriptors, reduced independently of material order.
        center=reduce_terms(q[...,None]*table[:,None],2,exact)
        mixed=table[:,None]-center[:,:,None]
        spread=reduce_terms(q[...,None]*mixed.square(),2,exact).clamp_min(0.).sqrt()
        population=reduce_terms(table*mask[...,None],1,exact)/mask.float().sum(1,keepdim=True)
        raw=g.clamp(.0001,.9999)
        stats=torch.stack((g,4.*g*(1.-g),torch.ones_like(g)),2)*links[...,None]
        adj=g.new_zeros(b,n,3)
        for idx in (geo["u"],geo["v"]):
            adj.scatter_add_(1,idx[...,None].expand(-1,-1,3),stats)
        counts=adj[...,:2]/adj[...,2:3].clamp_min(1.)
        entropy=reduce_terms(-q*(q+.000001).log(),2,exact)
        common=torch.cat((center,spread,counts,entropy[...,None]),2)
        h=self.encode(torch.cat((self.node(node).float(),node[:,:,-1],geo["sites"],common),2))
        h=self.local1(h,h,geo["joint"])
        h=self.local2(h,h,geo["joint"])
        dt=self.mat(typed.flatten(1,2)).reshape(b,n,k,32)
        proto=torch.cat((q[...,None],(q+.00001).log()[...,None],
              table[:,None].expand(-1,n,-1,-1),mixed,(table-population[:,None])[:,None].expand(-1,n,-1,-1)),-1)
        slots=self.propose(torch.cat((h[:,:,None].expand(-1,-1,k,-1),dt,typed[:,:,:,-1],proto),3))
        slots=self.compare(slots,mask)
        sequence=slots.transpose(1,2).reshape(b*k,n,64)
        attention=geo["joint"][:,None].expand(-1,k,-1,-1,-1).flatten(0,1)
        sequence=self.consistency(sequence,sequence,attention)
        slots=sequence.view(b,k,n,64).transpose(1,2)
        correction=self.adjust(slots).squeeze(-1).float().clamp(-6.,6.)
        updated=normalized((q+1.e-6).log()+correction,mask[:,None],exact)
        aggregate=reduce_terms(slots.float()*updated[...,None],2,exact)
        h=h+self.fuse(aggregate)
        pick=lambda idx:h.gather(1,idx[...,None].expand(-1,-1,64))
        l,r=pick(geo["u"]),pick(geo["v"])
        class_pick=lambda idx:q.gather(1,idx[...,None].expand(-1,-1,k))
        same=reduce_terms(torch.minimum(class_pick(geo["u"]),class_pick(geo["v"])),2,exact)
        prior=torch.stack((g,raw.logit().clamp(-8.,8.),same,
                           entropy.gather(1,geo["u"]),entropy.gather(1,geo["v"])),2)
        link_input=torch.cat(((l+r)*.5,(l-r).abs(),self.edge(link).float(),link[:,:,-1],geo["edge"],prior),2)
        h2=self.bond(link_input)
        change=self.risk(self.query(h2,h,geo["attend"])).squeeze(-1).float().clamp(-8.,8.)
        return correction,change


def update(q,g,mask,delta,offset,weights):
    alpha,beta,cut=weights
    prob=normalized((q+1.e-6).log()+alpha*delta,mask[:,None],True)
    gaps=(g.clamp(.0001,.9999).logit()+beta*offset).sigmoid()
    return dict(prob=prob,gaps=gaps,absent=gaps>=cut)


def propose(m,est,p,model,features):
    q=est["prob"]
    mask=torch.ones(p["materials"].shape[:2],device=m.device,dtype=torch.bool)
    b=len(q)
    geo={key:v[None].expand(b,*v.shape) for key,v in layout(m).items()}
    ok=torch.ones_like(est["absent"])
    change,offset=model(q,est["gaps"],p["materials"],mask,features["node"],features["typed"],features["link"],geo,ok)
    return change,offset,mask


def reconsider(m,physics,p,image,est,model,settings,initial=None):
    values=basis(m,p,physics,image,est) if initial is None else initial
    dx,dg,mask=propose(m,est,p,model,values)
    z=update(est["prob"],est["gaps"],mask,dx,dg,settings)
    visible=(image[...,3]>0).flatten(1).any(1)
    return {k:torch.where(visible.view(-1,*([1]*(v.ndim-1))),v,est[k]) for k,v in z.items()}


def materialize(seed,version,device="cuda",lock=None):
    f=ROOT/"private"/f"{version}_{seed}.pt"
    if lock is not None:
        assert sha(f)==lock["weights"][f.name]
    model=Revision()
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
    return model.to(device).eval().requires_grad_(False)


def addon(seed,tag):
    policy=read(ROOT/"records"/tag/"ok-0000.json")["result"]
    assert policy["version"]=="residual"
    return materialize(seed,"residual"),policy["best"]


def objective(net,d,geo,idx,version):
    f=lambda key:d[version+"_"+key][idx].float()
    g={k:v[d["shape"][idx]] for k,v in geo.items()}
    mu,post,table,active=d["q"][idx],d["g"][idx],d["materials"][idx],d["mask"][idx]
    p,r=net(mu,post,table,active,f("node"),f("typed"),f("link"),g,d["edges"][idx])
    logits=(mu+.000001).log()+p
    guess=normalized(logits,active[:,None],False)
    residual=guess-d["prob"][idx]
    gap=post.clamp(.0001,.9999).logit()+r
    target=d["absent"][idx].float()
    material=2.4*residual.square().sum(2)+3.8*(residual@table).float().square().sum(2)
    penalty=torch.nn.functional.binary_cross_entropy_with_logits(gap,target,reduction="none")
    edge=penalty+.7*(gap.sigmoid()-target).square()
    mean=lambda a,m:(a*m).sum()/m.sum().clamp_min(1.)
    return mean(material,d["sites"][idx])+mean(edge,d["edges"][idx])*1.35
