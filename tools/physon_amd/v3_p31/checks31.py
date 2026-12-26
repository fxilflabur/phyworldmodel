"""Stage 3.0 verification: frozen inputs, interface counts, physical invariants and causal model wiring."""
from pathlib import Path
import os
import sys
from collections import Counter

import numpy as np
import torch
from model31 import (W,S,Q,P2,ROOT,SEAL,AP_DIR,DT,ARMS,SEEDS,pack,digest,read_json,save_json,
                     old_data,data_from,features,model,coarse,LastAttention,TemporalAP)


def mechanics():
    """Independent test of the planned bond-to-parent interface, not a dynamic-fracture rollout."""
    def forces(x,edges,alive):
        active=edges[alive]
        force=np.zeros_like(x)
        dx=x[active[:,1]]-x[active[:,0]]
        length=np.linalg.norm(dx,axis=1,keepdims=True)
        assert (length>0).all()
        pair=2*(length-1)*dx/length
        np.add.at(force,active[:,0],pair)
        np.add.at(force,active[:,1],-pair)
        return force
    x=np.array([[0.,0.],[0.,1.],[1.2,0.],[1.2,1.]])
    edge=np.array([[0,2],[1,3]])
    f2,f1,f0=[forces(x,edge,np.array(mask,dtype=bool)) for mask in ((1,1),(0,1),(0,0))]
    assert np.allclose(f2[:2].sum(0),[.8,0.]) and np.allclose(f1[:2].sum(0),[.4,0.])
    assert not f1[[0,2]].any() and not f0.any()
    assert not forces(x,edge[:1],np.array([False])).any()
    assert np.allclose(forces(x,edge[::-1],np.ones(2,bool)),f2)
    perm=np.array([3,0,2,1])
    assert np.allclose(forces(x[perm],np.argsort(perm)[edge],np.ones(2,bool)),f2[perm])
    impulse=0.
    for f in (f1,f2):
        impulse=max(impulse,float(np.abs(f.sum(0)).max()))
        assert abs(np.sum(x[:,0]*f[:,1]-x[:,1]*f[:,0]))<1e-12
    assert impulse<1e-12
    xx=x.copy()
    vv=np.zeros_like(x)
    for _ in range(4):
        servo=4*(x-xx)-.6*vv
        vv=(vv+.03*servo)*(1-.35*.03)
        xx+=.03*vv
    assert np.array_equal(xx,x) and not vv.any()
    # Independent closed-form affine propagation vs explicit serial 0.03 substeps.
    mat=np.array([[1-4*.03**2*(1-.35*.03),.03*(1-.6*.03)*(1-.35*.03)],
                  [-4*.03*(1-.35*.03),(1-.6*.03)*(1-.35*.03)]])
    goal=x*1.05
    for _ in range(4):
        vv=(vv+.03*(4*(goal-xx)-.6*vv))*(1-.35*.03)
        xx+=.03*vv
    alt=goal+np.linalg.matrix_power(mat,4)[0,0]*(x-goal)
    servo_error=float(abs(xx-alt).max())
    assert servo_error<1e-12
    return dict(bridge_removed=True,parallel_survived=True,last_bond_removed=True,
                permutation=True,opposite_residual=impulse,servo_error=servo_error,rest_stable=True)


def preflight():
    old=P2.with_name(P2.name+"-review")
    assert digest(SEAL)=="1743ab6643d371cc13f323b01b97799f09156a45ac6fff3d149e5ff13156450c"
    ext=old/"records/locked.json"
    assert digest(ext)=="7259157f2fcc144c296da8c596429e6c991ca2a3bfa89a02c307319ba6b19934"
    sizes=[]
    for root,source in [(Q,SEAL),(Q/"extension",ext)]:
        arts=read_json(source)["artifacts"]
        for name,sha in arts.items():
            assert digest(root/"models"/name)==sha,name
        sizes.append(len(arts))
    assert sizes==[55,15]
    files={}
    for root,phase in [(P2,"test-rest"),(old,"review-rest")]:
        q=read_json(root/"records"/phase/"queue.json")
        for f,sha in q["sources"].items():
            if f.endswith(".py"):
                assert digest(root/"src"/f)==sha,f
                files[f"{phase}/{f}"]=sha
    plan=read_json(W/"protocol/P3-first-matrix.json")
    assert digest(W/"protocol/P3-first-matrix.json")=="f1b8767607e45c060680a4e6e43ce09712a569c0ac248c7219bc4d1445e7e35a"
    fp=Q/"data/coarse.pt"
    sha=digest(fp)
    assert sha=="e06e1963a9bed1e15b6d0c42a7b2161c224c945b163088828361209f9c14bcfd"
    raw=pack(fp)
    assert list(raw["feat"].shape)==[1024,65,100,32]
    pilot={}
    for key,lo,hi,m in [("fit",0,608,16),("dev",716,793,4)]:
        group=raw["mode"][lo:hi].numpy()
        ids=np.concatenate([np.flatnonzero(group==i)[:m] for i in range(4)]).tolist()
        assert len(ids)==4*m and len(set(ids))==4*m
        pilot[key]=ids
    with np.load(ROOT/"amd_v03_p0/data_v4/scene_0000.npz") as z:
        a,b,rest=z["src"],z["dst"],z["rest"]
        pos=z["x0"]
        assert len(set(zip(a.tolist(),b.tolist())))==len(a)==15130 and (a<b).all()
        assert np.allclose(np.linalg.norm(pos[a]-pos[b],axis=1),rest)
    coarse_id=lambda idx:(idx//40//4)*10+(idx%40//4)
    i,j=coarse_id(a),coarse_id(b)
    inside=np.bincount(i[i==j],minlength=100)
    cross=Counter(zip(np.minimum(i,j)[i!=j].tolist(),np.maximum(i,j)[i!=j].tolist()))
    assert (inside==82).all() and len(cross)==342 and sum(cross.values())==6930
    assert Counter(cross.values())=={34:180,5:162}
    candidates=sum(int(inside[k]) for k in range(100) if 2<=k%10<=7 and 2<=k//10<=7)
    assert candidates==2952
    # Recompute directly from raw geometry, including all interfaces; compare slices from the data pack.
    import prepare
    prepare.initialize()
    samples=0
    for idx in [pilot["fit"][16*k] for k in range(4)]+[716+i for i in pilot["dev"][::4]]:
        with np.load(ROOT/f"amd_v03_p0/data_v4/scene_{idx:04d}.npz") as f:
            z=dict(f)
        orig=prepare.history(z)
        for key in ["feat","res","external","axis","obs"]:
            assert np.allclose(orig[key],raw[key][idx].numpy(),atol=1.e-6,rtol=1.e-6)
        for t in (19,24,48):
            changed=dict(z)
            for name in ("positions","damage","broken"):
                arr=z[name].copy()
                arr[t+1:]=~arr[t+1:] if name=="broken" else np.nan
                changed[name]=arr
            with np.errstate(invalid="ignore"):
                mod=prepare.history(changed)
            for key in ("feat","res","external"):
                assert np.array_equal(mod[key][:t+1],orig[key][:t+1])
            samples+=1
    meta=dict(pilot=pilot,source=files,artifacts=sizes,coarse_sha=sha,corrupt_future_raw=samples,
              topology=dict(edges=len(a),intra=int(inside.sum()),cross=int(sum(cross.values())),
                            pairs=len(cross),center=candidates,unique=True),mechanics=mechanics(),
              plan_hash=digest(W/"protocol/P3-first-matrix.json"),protocol_hash=digest(W/"protocol/PROTOCOL-v0.3-P31.md"))
    save_json(W/"records/preflight.json",meta)
    print("INPUT CHECKS OK",sizes,samples,meta["topology"],meta["mechanics"],flush=True)


def parity(device):
    torch.manual_seed(300)
    m=LastAttention().to(device)
    x=torch.randn(16,32,96,device=device,requires_grad=True)
    full=m.full(x)
    fast=m.last(x[-1],m.project(x))
    args=(x,*list(m.parameters()))
    ref=torch.autograd.grad(full.square().mean(),args)
    test=torch.autograd.grad(fast.square().mean(),args)
    ae=float((full-fast).detach().abs().max())
    grad=max(float((a-b).abs().max()) for a,b in zip(ref,test))
    assert ae<1e-5 and grad<1e-6,(ae,grad)
    return dict(fp32_max=ae,grad_max=grad)


def smoke_components(seed):
    import fine,policy
    ext=P2.with_name(P2.name+"-review")
    sys.path.append(str(ext/"src"))
    from small import Tiny
    pkg=pack(ROOT/"amd_v03_p1/processed/p1_fine_patches.pt")
    m=fine.Fine(pkg["ls"],pkg["ld"],True)
    m.load_state_dict(pack(AP_DIR/f"FC_{seed}.pt"))
    m=m.cuda().eval()
    tiny=Tiny()
    tiny.load_state_dict(pack(Q/f"extension/models/tiny_{seed}.pt"))
    tiny=tiny.cuda().eval()
    router=policy.Router()
    router.load_state_dict(pack(Q/f"extension/models/newpolicy_{seed}.pt"))
    router=router.cuda().eval()
    oldrouter=policy.Router()
    oldrouter.load_state_dict(pack(AP_DIR/f"policy_{seed}.pt"))
    oldrouter=oldrouter.cuda().eval()
    ctx=pack(Q/f"work/context_{seed}.pt")["context"]
    assert digest(Q/f"work/context_{seed}.pt")==read_json(SEAL)["contexts"][str(seed)]
    ids=[i*10+j for i in range(2,8) for j in range(2,8)]
    h=ctx[716,0,ids].cuda()[None]
    z=router(h,torch.tensor([.2],device="cuda"))[0]
    z0=oldrouter(h,torch.tensor([.2],device="cuda"))[0]
    assert torch.isfinite(z0).all() and torch.isfinite(z).all()
    keep=policy.select(z,torch.tensor([7],device="cuda")).flatten()
    assert keep.sum()==7
    nx=pkg["val_nx"][:36].float().cuda()
    ex=pkg["val_ex"][:36].float().cuda()
    par=read_json(P2/"records/dataset.json")["params"]
    ex[:,:,5]=(ex[:,:,2].float()*(par["slope"]/5.)+par["bias"]).clamp(-30,30).half().float()
    cm=pkg["center_bond_mask"].cuda()
    low=tiny.logits(ex[:,cm])
    high=fine.survival_prob_and_logit(m(nx[keep],ex[keep],h[0,keep])[0][:,cm])[1]
    for score,p in [(low,read_json(Q/f"extension/models/tiny_{seed}.json")),
                    (high,read_json(AP_DIR/f"FC_{seed}.json")["fine"])]:
        assert torch.isfinite(score*p["scale"]+p["bias"]).all() and p["scale"]>0
    return dict(seed=seed,restored=["FC","Tiny","newpolicy","policy"],selected=int(keep.sum()),candidates=36)


def wiring():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    p=parity("cuda")
    data=old_data("dev")
    original=read_json(W/"records/preflight.json")
    indices=torch.tensor(original["pilot"]["dev"][:4],device="cuda")
    t=torch.tensor([19,24,30,48],device="cuda")
    n=torch.arange(4,device="cuda")
    clean={k:(v[indices].clone() if k!="offsets" and k!="lags" else v) for k,v in data.items()}
    corrupt={k:v.clone() for k,v in clean.items()}
    for ii,tt in enumerate(t.cpu().tolist()):
        for key in ["res","feat"]:
            corrupt[key][ii,tt+1:]=torch.nan
    out={}
    restored=[]
    with torch.no_grad():
        for seed in SEEDS:
            restored.append(smoke_components(seed))
            ap=model("AP",seed)
            x,state,ext=coarse.inputs_at(clean,n,t)
            ref=ap.base(x,state,ext,16,True)[0]
            args=features(clean,n,t,"AP")
            assert torch.equal(ref,ap(*args)[0])
            for arm in ARMS[1:]:
                m=model(arm,seed).eval()
                ins=features(clean,n,t,arm)
                bad=features(corrupt,n,t,arm)
                assert all(torch.equal(u,v) for u,v in zip(ins,bad))
                bypass=m(*ins,bypass=True)[0]
                assert torch.equal(x,ins[0][:,-1]) and torch.equal(state,ins[1]) and torch.equal(ext,ins[2])
                old_layout=m.base(ins[0][:,-1],ins[1],ins[2],16,True)[0]
                layout_diff=float((old_layout-ref).abs().max())
                if not torch.equal(ref,bypass):
                    raise AssertionError((arm,"AP bypass after contiguous",float((ref-bypass).abs().max()),layout_diff))
                y=m(*ins)[0]
                assert torch.isfinite(y).all() and torch.equal(y,m(*bad,aux=False)[0])
                changed=m(*ins,intervene=True,aux=False)[0]
                effect=float((y[:,0,:,2:]-changed[:,0,:,2:]).abs().max())
                assert effect>1e-10
                alt=ins[2].clone()
                alt[:,:,1]=0.
                alt[:,:,3]=1.
                delta=float((m(ins[0],ins[1],alt)[0]-y).abs().max())
                assert delta>1e-10
                perm=n.flip(0)
                xe=m(*(a[perm] for a in ins))[0][perm]
                order_error=float((xe-y).abs().max())
                assert order_error<1e-6
                full_error=float((m(*ins,full_attention=True)[0]-y).abs().max()) if arm=="T" else 0.
                assert full_error<1e-5
                out[f"{arm}_{seed}"]=dict(bypass=0.,strided_ap_max_diff=layout_diff,future=0.,aux=0.,readout_delta=effect,action_delta=delta,
                                            order_delta=order_error,full_error=full_error,params=sum(z.numel() for z in m.parameters()))
    return dict(controls=out,restored=restored,parity=p,status="PASS")


if __name__=="__main__":
    preflight()
