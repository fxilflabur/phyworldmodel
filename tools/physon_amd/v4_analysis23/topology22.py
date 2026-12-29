"""New paired counterfactuals on frozen geometry and identical visible initial motion."""
import sys
from pathlib import Path
import numpy as np
import torch
import os
FROZEN="3e6234ccf40324201ca8e5e5bec2ff59436fceb2210b51ef3a776ab9e1ad83ce"
sys.path.insert(0,str(Path(os.environ["FT_ROOT"])/"bundles"/FROZEN[:16]))
from common import ROOT,RECEIPT,SEEDS,runtime,write,load,save,sha,timed,numpy,HERE
from glass22 import Glass,source,capture,membership,METRICS

HASHES=[]
def masks(src):
    # Classes depend only on geometry. Every permutation preserves their full count vector.
    live=[]
    for f in (1,2,4):
        path=ROOT/"records/unload_long"/f"glass{f}.npz"
        z=load(path)
        assert z["modes"][0]=="release"
        HASHES.append(sha(path))
        live.append(z["live"][0].copy())
        if f==1:
            free=z["live"][2].copy()
            gravity=z["live"][1].copy()
    a,b,core=src["a"],src["b"],src["core"]
    release=live[0]
    active=b<245
    ref=src["x"][0]
    rim=np.abs(ref[:,:2]).max(1)>2.9
    classes=(core[a].astype(int)+core[b].astype(int))*100+(rim[a].astype(int)+rim[b].astype(int))*10
    classes+=np.rint(((ref[a]-ref[b])**2).sum(1)).astype(int)
    blocks=[np.where(active&(classes==k))[0] for k in np.unique(classes[active])]
    m=[np.ones_like(release),*live,free,gravity]
    labels=["intact","dt1","dt2","dt4","free","gravity"]
    for j in range(16):
        rng=np.random.default_rng([20261229,22,2800,j])
        clone=release.copy()
        for ix in blocks:
            clone[ix]=rng.permutation(clone[ix])
            assert clone[ix].sum()==release[ix].sum()
        m.append(clone)
        labels.append(f"perm{j:02d}")
    m=np.stack(m)
    m[:,~active]=True
    assert np.unique(m,axis=0).shape[0]==len(m)
    return m,labels


def one(app,src,prior,ref=False):
    m=app.primary.domain((7,7,5))[0]
    heights=[float(src["x"][0,245:,2].mean()),5.5]
    n=len(prior)
    sim=Glass(app,src,tuple(["gravity"]*(2*n)))
    sim.x.copy_(sim.anchor)
    sim.v.zero_()
    if ref:
        sim.flags["reference"].fill_(True)
        shell=torch.zeros(2*n,m.n,dtype=torch.long,device=m.device)
        shell[:,m.core]=-1
        stub=dict(x=sim.anchor.float(),v=sim.anchor.float()*0,shell=shell,
             mass=torch.full_like(shell,1.18,dtype=torch.float32),materials=sim.repeat(src["materials"][0]))
        w=m.world(stub,None,torch.ones_like(shell[:,m.core]).float(),torch.zeros(2*n,len(m.edges),device=m.device,dtype=torch.bool))
        sim.spring=w.spring
        sim.damper=w.damping
    for j,height in enumerate(heights):
        sl=slice(j*n,(j+1)*n)
        sim.x[sl,245:,2]+=height-sim.x[sl,245:,2].mean(1)[:,None]
        assert torch.equal(sim.x[sl],sim.x[j*n:j*n+1].expand(n,-1,-1))
    sim.live.copy_(torch.as_tensor(prior,device=m.device).repeat(2,1))
    sim.first.copy_((~sim.live).double())
    _,attached=membership(m,sim.live)
    a,*_=sim.public(m,sim.x,sim.v,sim.live)
    sim.history.copy_(a[:,:,None].expand(-1,-1,4,-1))
    k=(sim.reference(sim.refmat,sim.history) if ref else sim.net.response(sim.mat,sim.history.float()))[0]
    sim.last_k.copy_(k)
    before=sim.live.clone()
    graph,out=capture(sim)
    q=torch.empty((600,2*n,len(METRICS)),dtype=torch.float64,device=m.device)
    centers=[]
    euc=[]
    for t in range(600):
        graph.replay()
        q[t].copy_(out)
        pos=sim.x[:,:245].view(2,n,245,3)
        euc.append((pos-pos[:,:1]).norm(dim=3).mean(2))
        centers.append(pos[:,:,122,2].clone())
    assert not (sim.live&~before).any() and torch.isfinite(q).all()
    assert not q[:,:,[METRICS.index(k) for k in ("invalid","dead_force","anchor_shift")]].any()
    assert q[:,:,METRICS.index("peak_power_defect")].max()<1.e-8
    region=(m.b<245)
    new=before&~sim.live&region
    outer=~m.mask[m.a]&~m.mask[m.b]&region
    impulse=q[:,:,METRICS.index("contact")]
    assert (impulse.sum(0)>0).all()
    timing=torch.where(new,(sim.first-160.).round(),0.).int()
    assert torch.equal(new.sum(1),(q[:,:,METRICS.index("new_breaks")].sum(0)).long())
    values=dict(first=timing[:,region],old=(~before&region).sum(1),new=new.sum(1),exterior=(new&outer).sum(1),
                onset=(impulse>0).long().argmax(0)+1,impulse=impulse.sum(0),peak=q[:,:,METRICS.index("max_displacement")].amax(0),
                down=-torch.stack(centers).amin(0).flatten(),equal_lower=.5*torch.stack(euc).mean(0).flatten())
    result={k:numpy(v).reshape(2,n,*v.shape[1:]) for k,v in values.items()}
    result["detached"]=(~attached).sum(1).reshape(2,n)
    return result


@torch.no_grad()
def execute():
    assert sha(HERE/"sources.json")==FROZEN
    src=source()
    prior,labels=masks(src)
    records=[]
    for key in (*SEEDS,0):
        with timed("matched_topology",len(labels)*2,seed=key):
            app=runtime(key or 101)
            record=one(app,src,prior,key==0)
            records.append(record)
        print("TOPOLOGY",key,record["new"][:,:6].tolist(),record["new"][:,6:].mean(1).tolist(),flush=True)
    tensors={k:np.stack([r[k] for r in records]) for k in records[0]}
    save(RECEIPT/"matched.npz",dict(labels=np.array(labels),prior=prior,seeds=np.array([*SEEDS,0]),**tensors))
    write(RECEIPT/"evidence.json",dict(inputs=HASHES,source=sha(__file__),base=FROZEN,seed_zero="explicit reference",
          output=sha(RECEIPT/"matched.npz"),masks=len(prior),heights=2,paths=len(labels)*2*len(records)))


if __name__=="__main__":
    execute()
