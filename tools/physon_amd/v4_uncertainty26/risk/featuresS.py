"""A fixed-size, reference-free projection of four predictive histories onto risky bonds."""
import torch
from common import solid
from bank26 import forecast,probabilities
from state26 import future

K=64
TIMES=4


def gather(v,idx):
    return v[torch.arange(len(v),device=v.device)[:,None],idx]


def public_features(app,m,p,model,paths):
    count=int((m.b<m.bound).sum())
    assert int(m.b[:count].max())<m.bound
    a,b=m.a[:count],m.b[:count]
    rest=m.rest[:count]
    B=len(p["x"])
    material=solid(app).encode(p["materials"])
    records=[]
    rank=[]
    static=[]
    for s,y in zip(model["bank"],paths):
        z=s["z"]
        field=p["shell"].float().clone()
        field[:,m.core]=z["material"]
        sd=torch.zeros_like(field)
        sd[:,m.core]=z["sd"]
        prob=rest.new_zeros(B,count)
        prob[:,m.edges]=z["prob"]
        u,v=field[:,a],field[:,b]
        hi,lo=torch.maximum(u,v),torch.minimum(u,v)
        prop=torch.bmm(torch.stack((1.-hi,hi-lo,lo),2),material)
        crit=prop[...,1]
        pos=y["x"][:,5:,:m.bound]
        strain=(pos[:,:,a]-pos[:,:,b]).norm(dim=-1)/rest-1.
        ratio=strain/crit[:,None]
        first=y["first"][:,:count]
        vote=(first>96)&(first<=160)
        # Mark every predicted new event before filling the remaining slots by tensile proximity.
        rank.append(5.*vote.float()+ratio.amax(1).clamp(-1.,2.)*(first>96)-2.*(first<=96))
        beliefs=torch.stack((u,v,sd[:,a]*4.,sd[:,b]*4.,prob,crit*10.,prop[...,0]/40.),-1)
        records.append((first,ratio,beliefs))
        hidden_gap=z["absent"].float()
        events=first>0
        old=(first<=80)&events
        f=y["pair"][:,:,:count].mean(1)
        occupied=(1.-z["prob"])*hidden_gap
        missed=z["prob"]*(1.-hidden_gap)
        fixed_index=m.edges
        size=m.eta[None].expand(B,-1)
        global_features=torch.stack((
            hidden_gap.sum(1)/40.,occupied.sum(1)/8.,missed.sum(1)/8.,
            (missed*f[:,fixed_index]).sum(1)/4.,
            old.sum(1)/16.,((first>80)&(first<=96)).sum(1)/8.,vote.sum(1)/16.,
            y["loss"][:,:,:count].mean(1).sum(1)/64.,z["sd"].mean(1)*8.,
            (z["prob"]*(1.-z["prob"])).sum(1)/12.,y["impulse"]/64.,
            y["charge"][:,0],y["charge"][:,1]*.4,y["charge"][:,2],
            p["v"][:,m.bound].norm(dim=-1)*.5,size[:,0]/8.,size[:,1]/6.,
            (f*old).sum(1),ratio.amax(1).clamp(0.,.95).mean(1),
            ((first>96)&(ratio.amax(1)>.85)).sum(1)/32.),-1)
        static.append(global_features)
    idx=torch.stack(rank,1).amax(1).topk(K,dim=1).indices
    geometry=m.ref[b[idx]]-m.ref[a[idx]]
    core=torch.stack((m.mask[a[idx]],m.mask[b[idx]]),-1).float()
    geom=torch.cat((geometry,core),-1)
    branch=[]
    sequence=[]
    votes=[]
    frame_end=torch.arange(112,161,16,device=m.device)
    for j,((first,ratio,beliefs),y) in enumerate(zip(records,paths)):
        gather_frames=lambda t:gather(t.transpose(1,2),idx).contiguous().view(B,K,4,-1)
        strain=gather_frames(ratio)
        force=gather_frames(y["pair"])
        loss=gather_frames(y["loss"])
        cut=gather(first,idx)
        vote=(cut>96)&(cut<=160)
        votes.append(vote)
        info=torch.stack(((cut==0).float(),((cut>0)&(cut<=96)).float(),vote.float(),
                          ((cut-96.)/64.).clamp(-1.,1.)),2)
        step=cut[:,:,None]
        series=torch.stack((strain.mean(-1),strain.amax(-1),strain[...,0],strain[...,-1],
                   strain[...,-1]-strain[...,0],force.mean(-1),force.amax(-1),loss.mean(-1),
                   (step>frame_end).float(),((step<=frame_end)&(step>frame_end-16)).float()),-1)
        sequence.append(series)
        branch.append(torch.cat((info,geom,gather(beliefs,idx)),2))
    costs=model["costs"]
    prior=model["weights"]
    sharp=probabilities(costs,model["mass"],512.)
    global_data=torch.stack(static,1)
    ident=torch.eye(4,device=m.device)[None].expand(B,-1,-1)
    log=torch.stack((costs,costs.log1p(),(costs-costs.amin(1,keepdim=True))*20.,prior,sharp,
                     model["mass"][:,None].expand_as(costs)/256.),2)
    global_data=torch.cat((global_data,ident,log),2)
    arrays=dict(sequence=torch.stack(sequence,2),token=torch.stack(branch,2),context=global_data,
                votes=torch.stack(votes,2).float())
    return {k:v.clamp(-8.,8.) for k,v in arrays.items()},idx,sharp


def project(app,shown,models):
    m,p=shown[4],shown[6]
    model=forecast(app,shown,models,4.)
    paths=[future(app,m,p,state) for state in model["bank"]]
    x,idx,sharp=public_features(app,m,p,model,paths)
    assert all(t.isfinite().all() for t in x.values())
    return model,paths,x,idx,sharp


def targets(m,model,paths,idx,ref):
    from scores26 import tally,events
    rows=[tally(m,y,ref) for y in paths]
    z={k:torch.stack([r[k] for r in rows],1) for k in rows[0]}
    z.update(events(m,paths,ref))
    cuts=gather(ref["first"],idx)
    z.update(actual=(cuts>96)&(cuts<=160),eligible=cuts>96)
    z["state_cost"]=torch.stack((z["position"],z["dynamic"],z["leakage"],z["support"]),-1).float()
    report=dict(residual=max([float(ref["residual"].max())]+[float(y["residual"].max()) for y in paths]),
                budget=max(float((y["budget"][...,0]-y["budget"][...,1]).max()) for y in paths),
                violations=sum(int(y["violations"].sum()) for y in paths))
    return z,report
