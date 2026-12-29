"""FT25M inputs. The motion stencil matches FT25, physical properties replace ordered categories."""
import torch
from model25 import DATES,DIM,mix,physical_scale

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
    from world24 import composition
    probability = mix(g,composition(m,p,est["prob"]))
    table = p["materials"].double()
    desc = torch.cat((table,table.square()),2)
    moments = torch.bmm(probability.double(),desc)
    mean = moments[:,:,:2]
    variance = (moments[:,:,2:]-mean.square()).clamp_min(0.)
    total = variance.sum(-1)*4.
    mass = mix(g,w.mass[:,:n]-.0625*g.nmid[:n])
    hard = torch.cat((mean.float(),total.float()[...,None],mass[...,None],
                      mix(g,m.mask[:n].float()[None].expand(batch,-1))[...,None]),-1)
    average = table.mean(1)
    spread = (table.square().mean(1)-average.square()).clamp_min(0.).sqrt()
    summary_props = torch.cat((average,spread),1).float()
    vel = specimen(p["v"][:,m.bound],basis)
    launch = specimen(p["x"][:,n:].mean(1),basis)
    launch[:,0] -= m.ref[:n,0].max()+2.
    cond = torch.cat((vel,launch,summary_props),1)[:,None].expand(-1,g.bound,-1)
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
    return dict(features=feat.half(),probability=probability,materials=p["materials"])
