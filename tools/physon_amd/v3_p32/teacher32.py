"""P0 material law at its native 0.03 step. Adds substep observation/supervision and first-hit storage.
The material fields used to simulate the reference are not exported as model inputs.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from core32 import W,S,ROOT,Mesh,B,GROUPS,COUNTS,STARTS,group_for,path_for,stamp,store,digest,now,read_json,SOLVER_HASH
from pd_reference_v4 import Peridynamic2DV4


class Reference(Peridynamic2DV4):
    def __init__(self,mesh):
        self.x0=mesh.x0
        self.src,self.dst,self.rest=mesh.s,mesh.d,mesh.rest
        self.side,self.n,self.nb=40,mesh.n,mesh.e
        self.device=mesh.device
        self.xm=.5*(self.x0[self.src,0]+self.x0[self.dst,0])
        self.ym=.5*(self.x0[self.src,1]+self.x0[self.dst,1])

    @torch.no_grad()
    def simulate_batch(
        self,
        seeds,
        steps=64,
        substeps=4,
        dt=0.03,
        strain_rates=None,
        load_modes=None,
        load_angles=None,
        ramp_times=None,
        notch_xs=None,
        notch_ys=None,
        notch_lens=None,
        notch_angles=None,
        hetero=0.25,
        stiffness_scales=None,
        crit_scales=None,
        k_base=2.0,
        damping=0.35,
        servo_k=4.0,
    ):
        B = len(seeds)
        if stiffness_scales is None:
            stiffness_scales = np.ones(B, dtype=np.float32)
        if crit_scales is None:
            crit_scales = np.ones(B, dtype=np.float32)
        if strain_rates is None:
            strain_rates = np.full(B, 0.068, dtype=np.float32)
        if load_modes is None:
            load_modes = np.zeros(B, dtype=np.int64)
        if load_angles is None:
            load_angles = np.zeros(B, dtype=np.float32)
        if ramp_times is None:
            ramp_times = np.full(B, 6.0, dtype=np.float32)
        if notch_xs is None:
            notch_xs = np.full(B, 0.30, dtype=np.float32)
        if notch_ys is None:
            notch_ys = np.full(B, 0.50, dtype=np.float32)
        if notch_lens is None:
            notch_lens = np.full(B, 0.28, dtype=np.float32)
        if notch_angles is None:
            notch_angles = np.zeros(B, dtype=np.float32)

        # CRITICAL FIX: Strictly independent RNG per scene i driven by seeds[i]!
        b_stiff_np = np.empty((B, self.nb), dtype=np.float32)
        b_crit_np = np.empty((B, self.nb), dtype=np.float32)
        for i in range(B):
            rng_i = np.random.default_rng(int(seeds[i]))
            b_stiff_np[i] = float(stiffness_scales[i]) * (1.0 + hetero * rng_i.uniform(-1.0, 1.0, self.nb))
            b_crit_np[i] = 0.095 * float(crit_scales[i]) * (1.0 + hetero * rng_i.uniform(-1.0, 1.0, self.nb))

        b_stiff = torch.from_numpy(b_stiff_np).to(self.device)
        b_crit = torch.from_numpy(b_crit_np).to(self.device)
        soft_limit = b_crit * 0.55

        center = self.x0.mean(0)
        x0_c = self.x0 - center  # [N, 2]
        x = x0_c.unsqueeze(0).repeat(B, 1, 1).clone()
        v = torch.zeros_like(x)
        damage = torch.zeros(B, self.nb, device=self.device)
        broken = torch.zeros(B, self.nb, dtype=torch.bool, device=self.device)

        init_cut = self._build_notch_masks(notch_xs, notch_ys, notch_lens, notch_angles, load_modes)
        broken[init_cut] = True
        damage[init_cut] = 1.0

        # Precompute per-scene unit linear deformation matrix A_i so goal(t) = x0_c @ (I + eps_now(t) * A_i)^T
        A_np = np.zeros((B, 2, 2), dtype=np.float32)
        for i in range(B):
            lm = int(load_modes[i])
            if lm == 0:
                A_np[i] = [[1.0, 0.0], [0.0, -0.2]]
            elif lm == 1:
                A_np[i] = [[-0.2, 0.0], [0.0, 1.0]]
            elif lm == 2:
                A_np[i] = [[0.82, 0.0], [0.0, 0.82]]
            else:
                th = float(load_angles[i])
                c, s = math.cos(th), math.sin(th)
                R = np.array([[c, -s], [s, c]], dtype=np.float32)
                D = np.array([[1.0, 0.0], [0.0, -0.2]], dtype=np.float32)
                A_np[i] = R @ D @ R.T
        A_t = torch.from_numpy(A_np).to(self.device)  # [B, 2, 2]
        # Precompute displacement basis delta_goal = x0_c @ A^T -> [B, N, 2]
        delta_goal = torch.einsum("nj,bkj->bnk", x0_c, A_t)

        rates_t = torch.tensor(np.asarray(strain_rates, dtype=np.float32), device=self.device)[:, None, None]
        ramp_t = torch.tensor(np.asarray(ramp_times, dtype=np.float32), device=self.device)[:, None, None].clamp_min(1e-4)
        x0_c_b = x0_c.unsqueeze(0)


        assert steps==64 and substeps==4 and dt==.03
        def series(n,*shape,dtype=torch.float32):
            return torch.empty((B,n,*shape),device=self.device,dtype=dtype)
        horizon=steps*substeps
        pos_hist=series(horizon+1,self.n,2)
        vel_hist=series(horizon+1,self.n,2)
        force_hist=series(horizon,self.n,2)
        mag_hist=series(horizon,self.nb,dtype=torch.float16)
        dmg_hist=series(horizon+1,self.nb,dtype=torch.float16)
        pos_hist[:,0]=x
        vel_hist[:,0]=v
        dmg_hist[:,0]=damage
        first=torch.full_like(broken,horizon+1,dtype=torch.int16)
        first[init_cut]=0
        t=0.
        for k in range(horizon):
            dx = x[:, self.dst] - x[:, self.src]
            length = dx.norm(dim=2).clamp_min(1e-6)
            stretch = (length - self.rest[None, :]) / self.rest[None, :]
            active = (~broken).float()
            mag = k_base * b_stiff * stretch * active
            pair = (mag / length)[:, :, None] * dx
            f = torch.zeros_like(x)
            f.index_add_(1, self.src, pair)
            f.index_add_(1, self.dst, -pair)
            t += dt
            phase = torch.clamp(t / ramp_t, max=1.0)
            eps_now = rates_t * phase
            goal = x0_c_b + eps_now * delta_goal
            servo = servo_k * (goal - x) - 0.6 * v
            v = (v + (f + servo) * dt) * (1.0 - damping * dt)
            x = x + v * dt
            inc = (stretch - soft_limit).clamp_min(0.0) * (2.5 * dt)
            damage = torch.where(broken, damage, torch.clamp(damage + inc, 0.0, 1.0))
            newly = (~broken) & ((stretch > b_crit) | (damage >= 1.0))
            broken = broken | newly
            damage[newly] = 1.0
            first[newly]=k+1
            pos_hist[:,k+1]=x
            vel_hist[:,k+1]=v
            force_hist[:,k]=f
            mag_hist[:,k]=mag
            dmg_hist[:,k+1]=damage
        return dict(x=pos_hist,v=vel_hist,internal=force_hist,mag=mag_hist,damage=dmg_hist,
                    first=first,axis=delta_goal,rate=rates_t.flatten(),ramp=ramp_t.flatten(),A=A_t)


def schedule(group):
    g=GROUPS.index(group)
    N=COUNTS[g]
    rng=np.random.default_rng(2026122700+g)
    m=np.tile(np.arange(4),N//4)
    rng.shuffle(m)
    def uniform(lo,hi):
        return rng.uniform(lo,hi,N).astype(np.float32)
    args=dict(strain_rates=uniform(.056,.082),ramp_times=uniform(4.2,6.8),
              stiffness_scales=uniform(.90,1.1),crit_scales=uniform(.66,.85),notch_lens=uniform(.2,.4),
              load_modes=m,load_angles=np.zeros(N,dtype=np.float32),notch_angles=np.zeros(N,dtype=np.float32),
              notch_xs=np.zeros(N,dtype=np.float32),notch_ys=np.zeros(N,dtype=np.float32))
    for i,mode in enumerate(m):
        if mode<=1:
            edge=float(rng.choice([-1.,1.]))
            pos=rng.uniform(.32,.68)
            x,y=(edge,pos) if mode==0 else (pos,edge)
            angle=rng.uniform(-.35,.35)
        elif mode==2:
            x,y=rng.uniform(.35,.65,2)
            angle=rng.uniform(-math.pi/2,math.pi/2)
        else:
            theta=rng.uniform(-.62,.62)+rng.choice([0.,math.pi/2])
            args["load_angles"][i]=theta
            x,y=rng.uniform(.34,.66,2)
            angle=theta+math.pi/2+rng.uniform(-.25,.25)
        args["notch_angles"][i],args["notch_xs"][i],args["notch_ys"][i]=angle,x,y
    if group=="test":
        # Balance controls and nominal arms independently.
        modes=np.concatenate([np.tile(np.arange(4),64),np.tile(np.arange(4),16)])
        rng.shuffle(modes[:256])
        rng.shuffle(modes[256:])
        # Reorder the already drawn geometry together with its load type.
        buckets=[list(np.where(m==k)[0]) for k in range(4)]
        order=[buckets[i].pop() for i in modes]
        args={k:v[order] for k,v in args.items()}
        args["strain_rates"][256:]=rng.uniform(.018,.030,64).astype(np.float32)
    return args

def one(mesh,group,start,count=B):
    args=schedule(group)
    sl=slice(start,start+count)
    a={k:v[sl] for k,v in args.items()}
    g=GROUPS.index(group)
    ids=np.arange(start,start+count)+STARTS[g]
    ref=Reference(mesh)
    out=ref.simulate_batch(ids,**a)
    out["mode"]=torch.as_tensor(a["load_modes"],device=mesh.device)
    out["material_id"]=torch.as_tensor(ids,device=mesh.device)
    return out


def transfer(out):
    return {k:v.cpu() for k,v in out.items()}


def write_data(group,index,out):
    f=path_for(group,index)
    store(f,out)
    sha=digest(f)
    return dict(name=f.name,sha=sha,size=f.stat().st_size)


def generate(job):
    started=stamp()
    group,origin=group_for(job)
    if group=="test":
        from gate32 import check_seal
        assert check_seal()["at"]<started
    assert digest(Path(os.environ["P0"])/"src/pd_reference_v4.py")==SOLVER_HASH
    m=Mesh()
    sample=[]
    files=[]
    paired=[]
    buffers=[None,None]
    amounts=np.zeros(4,np.int64)
    start=now()
    with ThreadPoolExecutor(2) as pool:
        writes=[]
        for j in range(origin,origin+64,B):
            a=torch.cuda.Event(enable_timing=True)
            b=torch.cuda.Event(enable_timing=True)
            t0=now()
            a.record()
            obs=one(m,group,j)
            b.record()
            compute=now()-t0
            assert torch.isfinite(obs["x"]).all() and torch.isfinite(obs["v"]).all()
            assert torch.isfinite(obs["mag"]).all() and torch.isfinite(obs["damage"]).all()
            assert (obs["x"].abs()<36.).all()
            if len(writes)>=2:
                files.append(writes.pop(0).result())
            slot=((j-origin)//B)%2
            alloc=now()
            if buffers[slot] is None:
                buffers[slot]={k:torch.empty_like(v,device="cpu",pin_memory=True) for k,v in obs.items()}
            host=buffers[slot]
            alloc_s=now()-alloc
            # Transfer calibration reads the exact same tensors, never creates extra scenes.
            if job==1:
                t=now()
                ref=transfer(obs)
                pageable=now()-t
            t=now()
            for k,v in obs.items():
                host[k].copy_(v,non_blocking=True)
            transfer_s=now()-t
            if job==1:
                assert all(torch.equal(host[k],ref[k]) for k in obs)
                paired.append(dict(pageable_s=pageable,pinned_s=transfer_s,bitwise_equal=True))
                del ref
            amounts+=np.bincount(host["mode"].numpy(),minlength=4)
            writes.append(pool.submit(write_data,group,j,host))
            sample.append(dict(batch=B,compute_s=compute,cuda_ms=a.elapsed_time(b),transfer_s=transfer_s,buffer_s=alloc_s))
            del obs,host
        files.extend(v.result() for v in writes)
    elapsed=now()-start
    print("GENERATED",group,origin,"64 scenes",elapsed,flush=True)
    return dict(group=group,offset=origin,at=started,files=files,samples=sample,paired_copy=paired,
                modes=amounts.tolist(),seconds=elapsed,rate=64/elapsed,
                steady_compute_rate=48/sum(z["compute_s"] for z in sample[1:]),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
