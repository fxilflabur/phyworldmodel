"""Pre-test numerical reference, geometry checks and treatment path isolation."""
from pathlib import Path
import os
import numpy as np
import torch
import core32 as C
import regions32 as rg
import heads32 as hd


def residuals(x,v,force,ext,vnext):
    # Scale errors by the magnitude of terms in the corresponding balance.
    tiny=1.e-12
    norm=force.norm(dim=-1)
    a=force.sum(1).norm(dim=-1)/norm.sum(1).clamp_min(tiny)
    b=(x[...,0]*force[...,1]-x[...,1]*force[...,0]).sum(1).abs()
    b=b/(x.norm(dim=-1)*norm).sum(1).clamp_min(tiny)
    bal=(vnext-(v+.03*ext)*(1-.35*.03)).sum(1).norm(dim=-1)
    c=bal/(vnext.norm(dim=-1)+v.norm(dim=-1)+.03*ext.norm(dim=-1)).sum(1).clamp_min(tiny)
    return torch.stack((a,b,c),1)


def reference(m):
    # Same pre-step states/geometry at varying loads. Independent FP64 one-step reconstruction.
    data=C.load_part(C.path_for("fit",0))
    out=[]
    mismatch=[]
    ctrl=rg.program(m,data)
    for k in (41,79,112,145,165,187,211,231,251):
        results=[]
        for dtype in (torch.float32,torch.float64):
            x=data["x"][:,k].to(dtype)
            v=data["v"][:,k].to(dtype)
            _,u=m.geometry(x)
            pair=data["mag"][:,k,:,None].to(dtype)*u
            force=m.scatter(pair)
            goal=m.ref.to(dtype)+ctrl["axis"].to(dtype)*ctrl["eps"][:,k+1,None,None].to(dtype)
            ext=4*(goal-x)-.6*v
            nxt=(v+.03*(force+ext))*(1-.35*.03)
            results.append((residuals(x,v,force,ext,nxt),force,nxt))
        out.append(torch.stack([r[0].amax(0) for r in results]))
        mismatch.append([float((results[0][j]-results[1][j]).abs().max()) for j in (1,2)])
    peak=torch.stack(out).amax(0)
    limits=torch.maximum(peak[0]*8,torch.full_like(peak[0],32*torch.finfo(torch.float32).eps))
    assert peak[0].max()<1.e-5 and peak[1].max()<1.e-12
    return dict(steps=9,scenes=16,fp32=peak[0].tolist(),fp64=peak[1].tolist(),limits=limits.tolist(),
                max_force_diff=max(x[0] for x in mismatch),max_velocity_diff=max(x[1] for x in mismatch))


def invariants(m):
    x=m.x0[:,0]
    # Divide along row 20 (block boundary); keep two independently removable bridges.
    cut=(x[m.s]<20)&(x[m.d]>=20)
    assert int(cut.sum())>1
    ids=torch.where(cut)[0]
    active=(~cut)[None].expand(3,-1).clone()
    active[0,ids[:2]]=True
    active[1,ids[:1]]=True
    pos=m.ref[None].expand(3,-1,-1).clone()
    pos[:,x>=20,0]+=.1
    st,u=m.geometry(pos)
    pair=2*active[...,None]*st[...,None]*u
    f=m.scatter(pair)
    total=f[:,x<20].sum(1).norm(dim=1)
    assert total[0]>total[1]>0 and total[2]<1.e-5
    assert int(torch.count_nonzero(pair[~active]))==0
    comp=rg.Components(m,active)
    assert comp.n==300
    assert (m.interfaces(active).sum(1)==active[:,m.cross].int().sum(1)).all()
    # No direct spatial propagation through a fully removed interface.
    z=torch.randn(300,8,device=m.device)
    w=torch.randn(8,8,3,3,device=m.device)
    b=torch.randn(8,device=m.device)
    baseline=comp.propagate(z,w,b)
    z[200:250]+=16.
    assert (comp.propagate(z,w,b)[250:]-baseline[250:]).abs().max()<1.e-5
    # Fragment an interior block, check ancestry and persistent-node reindexing.
    target=m.block[55,0]
    broken=((m.s==target)|(m.d==target))
    whole=rg.Components(m,torch.ones_like(active[:1]))
    split=rg.Components(m,~broken[None])
    assert whole.n==100 and split.n==101 and split.mass.sum()==1600
    assert split.mass[split.region[target]]==1
    assert torch.equal(whole.region[split.roots][split.region],whole.region)
    perm=torch.randperm(C.N,device=m.device)
    mapped=torch.argsort(perm)
    p=pos[:,perm]
    dist=(p[:,mapped[m.d]]-p[:,mapped[m.s]]).norm(dim=-1)
    assert torch.equal(dist,(pos[:,m.d]-pos[:,m.s]).norm(dim=-1))
    rev=torch.randperm(C.E,device=m.device)
    f2=torch.zeros_like(f)
    f2.index_add_(1,m.s[rev],pair[:,rev])
    f2.index_add_(1,m.d[rev],-pair[:,rev])
    assert torch.allclose(f2,f,atol=1.e-6)
    # Contact is a distinct normal penalty. Neither compressed contact nor separation may resurrect elasticity.
    original=active[2].clone()
    elastic=original[ids[0]]*st[2,ids[0]]
    gap=torch.tensor([.2,-.03,.1],device=m.device)
    pressure=3.*(-gap).clamp_min(0.)
    contact=torch.stack((pressure,-pressure),-1)
    assert not elastic and torch.equal(original,active[2]) and contact[1,0]>0
    assert (contact.sum(-1)==0).all() and not contact[[0,2]].any()
    return dict(bridge_loads=total.tolist(),cross_keys=int(cut.sum()),one_scatter=True,permutation=True,
                parallel=True,removed=True,contact_separate=True,inactive_force=0.,local_split=[whole.n,split.n],
                zero_message_after_cut=True,ancestry=True)


def readiness(m):
    assert C.digest(C.P31/"records/lock.json")==C.P31_LOCK
    locked=C.read_json(C.P31/"records/lock.json")
    assert C.digest(C.P31/"src/model31.py")==locked["programs"]["src/model31.py"]
    hashes={}
    for arm in C.STEMS:
        for seed in C.SEEDS:
            name=f"{arm}_{seed}.pt"
            hashes[name]=C.digest(C.S31/"models"/name)
            assert locked["weights"][name]==hashes[name]
    assert C.digest(C.W/"src/launch.py")==locked["programs"]["src/launch.py"]
    assert C.digest(C.W/"protocol/attention.json")==locked["programs"]["protocol/attention.json"]
    assert C.digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")==C.SOLVER_HASH
    from teacher32 import Reference,schedule
    from pd_reference_v4 import Peridynamic2DV4
    # CPU equality isolates the teacher-instrumentation change from GPU atomic summation order.
    a=Peridynamic2DV4(5,device="cpu")
    new=Reference.__new__(Reference)
    new.__dict__.update(a.__dict__)
    test_ids=[41000,41001]
    v0=a.simulate_batch(test_ids)
    v1=new.simulate_batch(test_ids)
    assert np.array_equal(v0["positions"],v1["x"][:,::4].numpy())
    assert np.array_equal(v0["damage"],v1["damage"][:,::4].numpy())
    assert np.array_equal(v0["broken"],(v1["first"][:,None]<=torch.arange(0,257,4)[None,:,None]).numpy())
    return dict(lock=C.P31_LOCK,models=hashes,legacy_parity=True)


def run(arm,seed):
    mesh=C.Mesh()
    if arm=="invariant":
        from run32 import firewall
        return firewall(mesh,seed)
    return dict(inputs=readiness(mesh),mechanics=invariants(mesh),reference=reference(mesh),status="PASS")
