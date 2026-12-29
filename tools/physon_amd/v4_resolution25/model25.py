"""Local material-coordinate Transformer for coarse-to-fine state correction."""
import torch
from torch import nn
from torch.nn import functional as F

DATES = tuple(range(8,81,8))
DIM = 64
WIDTH = 64
DEPTH = 3
HEADS = 4


class Attention(nn.Module):
    """Pre-norm self-attention, residual and pointwise feed-forward sublayer."""
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2*WIDTH),
                                nn.GELU(approximate="tanh"), nn.Linear(2*WIDTH,WIDTH))

    def forward(self, u):
        b,t,_ = u.shape
        q,k,v = self.qkv(self.norm(u)).reshape(b,t,3,HEADS,WIDTH//HEADS).permute(2,0,3,1,4).unbind()
        z = F.scaled_dot_product_attention(q,k,v)
        u = u+self.out(z.transpose(1,2).reshape(b,t,WIDTH))
        return u+self.ff(u)


class LiftTransformer(nn.Module):
    """Tokens for the ten recorded times. Only past samples exist at the output instant."""
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(DIM, WIDTH)
        self.clock = nn.Parameter(torch.randn(len(DATES),WIDTH)*.08)
        self.blocks = nn.Sequential(*(Attention() for _ in range(DEPTH)))
        self.read = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH,6))
        nn.init.normal_(self.read[-1].weight,std=.01)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, q):
        z = self.input(q.flatten(0,1))
        h = self.blocks(z+self.clock.to(z.dtype))
        return self.read(h[:,-1]).float().view(q.shape[0],q.shape[1],6)


def loss(net, batch, indices):
    target = batch["target"][indices]
    pred = net(batch["features"][indices])
    # Each population (old nodes, added midpoints) contributes, with greater weight
    # to the identified old nodes. Smooth absolute error bounds the influence of tails.
    b = 150
    error = ((pred-target).square()+.03**2).sqrt()-.03
    return .72*error[:,:b].mean()+.28*error[:,b:].mean()


def physical_scale(g):
    old = g.old.bound
    std = g.ref.new_tensor([[.018]*3+[.14]*3, [.060]*3+[.36]*3])
    return torch.cat((std[:1].expand(old,-1),std[1:].expand(g.count_new,-1)))


def mix(g, values):
    return torch.cat((values[:,:g.old.bound],.5*(values[:,g.p]+values[:,g.q])),1)


def tokens(g, p, est, w):
    from matter16 import specimen
    m = g.old
    if w.m is not m or w.step != 80 or w.net is None:
        raise ValueError("expected predicted step-80 history")
    n = m.bound
    batch = len(w.x)
    shape = tuple(m.shape)
    if n != shape[0]*shape[1]*shape[2] or m.cut:
        raise ValueError("expected full brick")
    basis = m.axes(p)
    v = specimen(torch.stack([w.frames[t][1][:,:n] for t in DATES],2),basis)
    u = specimen(torch.stack([w.frames[t][0][:,:n]-p["x"][:,:n] for t in DATES],2),basis)
    # Site motion, projected endpoint mismatch, and signed axial Laplacians of motion.
    r = torch.cat((u*4.,v),-1)
    core = mix(g,r)
    delta = torch.cat((torch.zeros_like(r),r[:,g.q]-r[:,g.p]),1)
    coarse = r.view(batch,*shape,len(DATES),6)
    spatial = []
    for j in range(3):
        ids = torch.arange(shape[j],device=m.device)
        a = coarse.index_select(1+j,(ids-1).clamp_min(0))
        b = coarse.index_select(1+j,(ids+1).clamp_max(shape[j]-1))
        spatial.append(mix(g,(a+b-2.*coarse).reshape_as(r)))
    # Dynamic broken incidences exclude the initially absent edges.
    broken = torch.stack([((w.first>0)&(w.first<=t)).float() for t in DATES],2)
    incidence = r.new_zeros(batch,m.n,len(DATES))
    incidence.index_add_(1,m.a,broken)
    incidence.index_add_(1,m.b,broken)
    own = torch.cat((torch.zeros_like(incidence[:,:n]), broken[:,g.parts]),1)
    # Relative distance to the impacted surface generalizes across brick lengths.
    ref = g.ref[:g.bound]
    coords = torch.stack(((ref[:,0]-ref[:,0].max())*.25,ref[:,1]*.5,ref[:,2]*.5),-1)
    orientation = torch.cat((torch.zeros_like(ref[:n]),m.ref[g.q]-m.ref[g.p]),0)
    boundary = (ref.abs()==m.ref[:n].abs().amax(0)).float()
    loc = torch.cat((coords,orientation,boundary),1)[None].expand(batch,-1,-1)
    mixture = p["shell"][:,:n].float().clone()
    mixture[:,m.core] = est["material"]
    mu = mix(g,mixture)
    table = p["materials"]
    props = (1.-mu[...,None])*table[:,:1]+mu[...,None]*table[:,1:]
    mass = mix(g,w.mass[:,:n]-.0625*g.nmid[:n])
    hard = torch.cat((props,mu[...,None],mass[...,None],mix(g,m.mask[:n].float()[None].expand(batch,-1))[...,None]),-1)
    vel = specimen(p["v"][:,m.bound],basis)
    launch = specimen(p["x"][:,n:].mean(1),basis)
    launch[:,0] -= m.ref[:n,0].max()+2.
    cond = torch.cat((vel,launch,table.flatten(1)),1)[:,None].expand(-1,g.bound,-1)
    summary = torch.cat((loc,hard,cond),-1)[:,:,None].expand(-1,-1,len(DATES),-1)
    dynamic = torch.cat((core,delta,*spatial,mix(g,incidence)[...,None],own[...,None]),-1)
    # Complement the even stencil by the signed x-axis first difference across stations.
    idx = torch.arange(shape[0],device=m.device)
    forward = coarse.index_select(1,(idx+1).clamp_max(shape[0]-1))
    backward = coarse.index_select(1,(idx-1).clamp_min(0))
    gradient = mix(g,(forward-backward).reshape_as(r))
    history = torch.stack((mix(g,v.norm(dim=-1)),mix(g,u.norm(dim=-1))),-1)
    feat = torch.cat((dynamic,summary,gradient,history),-1)
    assert feat.shape==(batch,g.bound,len(DATES),DIM)
    return feat


def labelled(g, p, est, w, truth):
    """Training only. No post-switch inputs or labels enter this loss."""
    from matter16 import specimen
    dx = truth.x[:,:g.bound]-mix(g,w.x)
    dv = truth.v[:,:g.bound]-mix(g,w.v)
    axes = g.old.axes(p)
    target = torch.cat((specimen(dx,axes),specimen(dv,axes)),-1)/physical_scale(g)
    feat = tokens(g,p,est,w).half()
    if not (feat.isfinite().all() and target.isfinite().all()):
        raise RuntimeError("bad training example")
    return dict(features=feat, target=target)


def propose(net, g, p, est, w, last=False):
    from matter16 import lab
    feat = tokens(g,p,est,w).half().float()
    if last:
        feat = feat[:,:,-1:].expand_as(feat)
    correction = net(feat)*physical_scale(g)
    axes = g.old.axes(p)
    dx, dv = (lab(a,axes) for a in correction.chunk(2,dim=-1))
    return dx, dv


def apply(g, w, delta, gain=1., continuous=False):
    x, v = g.interpolate(w.x), g.interpolate(w.v)
    dx, dv = delta
    # Explicit radial safety clips in grid units, not per-axis clipping.
    limit = g.ref.new_full((g.bound,),.30)
    limit[:g.old.bound] = .12
    def cap(v, maxnorm):
        return v*(maxnorm[None]/v.norm(dim=-1).clamp_min(1.e-9)).clamp_max(1.)[...,None]
    if not continuous:
        x[:,:g.bound] += cap(dx*gain,limit)
    v[:,:g.bound] += cap(dv*gain,limit*9.)
    return x,v
