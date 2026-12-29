"""Post-impact audit of the FT10 skywalk shot. The time origin for this continuation is step 160.

Energy is a spring storage proxy using the force law f = k * extension / rest length.
All storage changes, velocity-dependent forces and fracture losses are accounted on the plate only.
"""
import math,sys,time,json
from pathlib import Path
import torch
import numpy as np
from common import ROOT,RECEIPT,solid,runtime,numpy,load,save,sha,timed,write,sync

INPUT="92c4b1afc9c36558b62ecd599dfb261287e2e02b32babac517c3446917b12cb7"
START=160
MODES=("release","gravity","free","ramp","no_more_breaks","fixed_k","reference","double_viscosity","nonincreasing","rest")
METRICS=("kinetic","elastic","dk","dk_positive","viscous","fracture","external","defect","breaks",
         "max_speed","max_force","peak_power_defect","dead_force","contact","anchor_shift","max_displacement",
         "peak_response","new_breaks","max_accel","invalid")
STATE=("x","v","live","history","last_k","first","clock")
TRANSITION=("dk","dk_positive","viscous","fracture","external","defect","contact","new_breaks")
PEAK=("peak_power_defect","dead_force","anchor_shift","peak_response","max_accel","invalid")


def source():
    path=ROOT/"private/skywalk.npz"
    if sha(path)!=INPUT:
        raise ValueError("Original shot digest required")
    return load(path)


def membership(m,live):
    """Endpoint connectivity to a fixed rim node, never classifying a floating component as supported."""
    left,right=numpy(m.a),numpy(m.b)
    fixed=(np.abs(numpy(m.ref)[:m.bound,:2]).max(1)>2.9)
    region=right<m.bound
    left,right=left[region],right[region]
    masks=[]
    for row in numpy(live)[:,region]:
        adj=[[] for _ in range(m.bound)]
        for a,b in zip(left[row],right[row]):
            adj[a].append(b)
            adj[b].append(a)
        seen=fixed.copy()
        q=list(np.flatnonzero(fixed))
        for a in q:
            for b in adj[a]:
                if not seen[b]:
                    seen[b]=True
                    q.append(b)
        masks.append(seen)
    return fixed,np.asarray(masks)


class Glass:
    def __init__(self,app,src,modes=MODES,factor=1):
        from bodies10 import public_frame,reference_response
        self.public=public_frame
        self.reference=reference_response
        self.net=solid(app)
        m,_,_=app.primary.domain((7,7,5))
        self.m=m
        assert np.array_equal(src["a"],numpy(m.a)) and np.array_equal(src["b"],numpy(m.b))
        assert np.array_equal(src["core"],numpy(m.mask))
        self.factor=factor
        self.h=.01/factor
        self.modes=modes
        N=len(modes)
        self.N=N
        self.B=m.bound
        def repeat(arr):
            x=torch.as_tensor(arr,device=m.device)
            return x[None].expand(N,*x.shape).contiguous().clone()
        self.repeat=repeat
        self.flags={k:m.ref.new_tensor([s==k for s in modes],dtype=torch.bool)[:,None] for k in MODES}
        self.region=(m.b<m.bound)[None]
        self.fixed=((m.ref[:,:2].abs().amax(1)>2.9)&~m.right)[None,:,None]
        self.active=~self.fixed&~m.right[None,:,None]
        self.anchor=repeat(src["x"][0])
        shell=torch.zeros(N,m.n,dtype=torch.long,device=m.device)
        shell[:,m.core]=-1
        p=dict(x=self.anchor.float(),v=self.anchor.float()*0,shell=shell,
               mass=torch.full_like(shell,1.18,dtype=torch.float32),materials=repeat(src["materials"][0]))
        full=torch.ones_like(shell[:,m.core]).float()
        absent=torch.zeros(N,len(m.edges),dtype=torch.bool,device=m.device)
        w=m.world(p,self.net,full,absent)
        self.mat=w.mat
        self.refmat=m.world(p,None,full,absent).mat
        self.spring=w.spring
        self.damper=w.damping
        self.mass=w.mass.double()
        self.ref_x=self.anchor[:,:self.B]
        self.force_z=m.ref.new_tensor([0.,0.,1.],dtype=torch.float64)
        self.g=torch.tensor(.014,dtype=torch.float32,device=m.device).double()
        self.right=m.right[None,:,None]
        self.full=m.ref.new_ones((N,m.e),dtype=torch.bool)
        self.proj0=repeat(src["x"][START,self.B:])
        self.orig_z=self.proj0[:,:,2].mean(1)
        self.disengaged=~(self.flags["gravity"]|self.flags["free"]|self.flags["ramp"])
        self.clock=torch.zeros(1,device=m.device,dtype=torch.float64)
        init=repeat(np.minimum(src["first"],START+1))
        intact=self.flags["rest"]
        def frame(step):
            # Explicitly truncate the prior at the acquisition boundary.
            x=torch.where(intact[...,None],self.anchor,repeat(src["x"][step]))
            v=torch.where(intact[...,None],0.,repeat(src["v"][step]))
            live=(init>step)|intact
            return x,v,live
        self.x,self.v,self.live=frame(START)
        self.first=torch.where(self.live,0.,init).double()
        seq=[]
        for i in range(START-4,START):
            a,_,_,_=self.public(m,*frame(i))
            seq.append(a)
        self.history=torch.stack(seq,2)
        k,_,_=self.net.response(self.mat,self.history.float())
        rk=self.reference(self.refmat,self.history)[0]
        self.last_k=torch.where(self.flags["reference"],rk,k.double()).clone()
        self.last_k=torch.where(self.flags["fixed_k"],self.mat[...,0].double(),self.last_k)
        self.forces=torch.zeros_like(self.x)
        self.initial=self.storage()

    def storage(self):
        _,strain,_,_=self.public(self.m,self.x,self.v,self.live)
        return self.kin()+(.5*self.last_k*self.m.rest*strain.square()*self.live*self.region).sum(1)

    def kin(self):
        return .5*(self.mass[:,:self.B,None]*self.v[:,:self.B].square()).sum((1,2))

    def state(self):
        return {name:getattr(self,name).clone() for name in STATE}

    def restore(self,z):
        for name,v in z.items():
            getattr(self,name).copy_(v)

    def step(self,phase):
        h,m=self.h,self.m
        x=self.x
        # Only the projectile feels gravity, as in the archived demo.
        g=self.flags["gravity"][:,None]*self.force_z*self.g/self.factor
        speed=torch.where(self.right,self.v-g,self.v)
        t=((self.clock+h)/.8).clamp(0.,1.)
        lift=t*t*(3.-2.*t)
        next_rock=self.proj0+(5.5-self.orig_z)[:,None,None]*lift*self.force_z
        imposed=(next_rock-x[:,self.B:])/h
        rock_velocity=torch.where(self.flags["ramp"][:,:,None],imposed,speed[:,self.B:])
        speed=torch.cat((speed[:,:self.B],rock_velocity),1)
        a,strain,u,op=self.public(m,x,speed,self.live)
        seq=torch.cat((self.history[:,:,1:],a[:,:,None]),2)
        if phase==0:
            self.history.copy_(seq)
        k,critical,vis=self.net.response(self.mat,seq.float())
        rk,rc,rv=self.reference(self.refmat,seq)
        ref=self.flags["reference"]
        k=torch.where(ref,rk,k.double())
        critical=torch.where(ref,rc,critical.double())
        vis=torch.where(ref,rv,vis.double())
        k=torch.where(self.flags["fixed_k"],self.mat[...,0].double(),k)
        k=torch.where(self.flags["nonincreasing"],torch.minimum(k,self.last_k),k)
        vis=torch.where(self.flags["double_viscosity"],vis*2.,vis)
        edge=(k*strain+vis*op)*self.live
        net=m.scatter(edge[...,None]*u,m.a,m.b)
        dist,normal,rel=m.geometry(x,speed,m.i,m.j)
        gap=(1.-dist).clamp_min(0.)
        push=(self.spring*gap-self.damper*rel).clamp_min(0.)*(gap>0.)*(~self.disengaged)
        external=m.scatter(-push[...,None]*normal,m.i,m.j)
        f=net+external
        self.forces.copy_(f)
        v1=speed+h*f/self.mass[...,None]
        x1=x+h*v1
        lock=self.right&self.disengaged[...,None]
        x1=torch.where(lock,x,x1)
        v1=torch.where(lock,0.,v1)
        x1=torch.cat((x1[:,:self.B],torch.where(self.flags["ramp"][:,:,None],next_rock,x1[:,self.B:])),1)
        x1=torch.where(self.fixed,self.anchor,x1)
        v1=torch.where(self.fixed,0.,v1)
        fail=self.live&(strain>critical)&~self.flags["no_more_breaks"]
        live=self.live&~fail
        after=(x1[:,m.b]-x1[:,m.a]).norm(dim=-1)/m.rest-1.
        storage=.5*m.rest*strain.square()*self.live*self.region
        store1=.5*m.rest*after.square()*k*self.region
        change=storage*(k-self.last_k)
        diss=(h*vis*op.square()*self.live*self.region).sum(1)
        torn=(store1*fail).sum(1)
        elastic=(store1*live).sum(1)
        before=self.kin()+(self.last_k*storage).sum(1)
        kin=.5*(self.mass[:,:self.B,None]*v1[:,:self.B].square()).sum((1,2))
        midpoint=.5*h*(speed[:,:self.B]+v1[:,:self.B])
        work=(external[:,:self.B]*midpoint).sum((1,2))
        power=(f[:,:self.B]*midpoint).sum((1,2))
        defect=kin+elastic-before-change.sum(1)-work+diss+torn
        bad=((k<=0)|(critical<=0)|(vis<0)|((self.first>0)&self.live)).sum(1)
        maxf=(self.active*f).norm(dim=2).amax(1)
        row=torch.stack((kin,elastic,change.sum(1),change.clamp_min(0.).sum(1),diss,torn,work,defect,
            (~live&self.region).sum(1),v1[:,:self.B].norm(dim=-1).amax(1),maxf,
            (kin-self.kin()-power).abs(),(edge*~self.live).abs().amax(1),push.sum(1)*h,
            ((x1-self.anchor)*self.fixed).abs().amax((1,2)),
            (x1[:,:self.B]-self.ref_x).norm(dim=2).amax(1),
            (k-self.last_k).abs().amax(1),(fail&self.region).sum(1),maxf/self.mass[:,0],bad),1)
        self.clock.add_(h)
        self.first.copy_(torch.where(fail,START+self.clock*100.,self.first))
        self.x.copy_(x1)
        self.v.copy_(v1)
        self.live.copy_(live)
        self.last_k.copy_(k)
        return row

    def tick(self):
        v=[self.step(j) for j in range(self.factor)]
        if self.factor==1:
            return v[0]
        a=torch.stack(v,0)
        return torch.stack([a[:,:,i].sum(0) if k in TRANSITION else
                            a[:,:,i].amax(0) if k in PEAK else a[-1,:,i]
                            for i,k in enumerate(METRICS)],1)


def capture(w):
    z=w.state()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            w.tick()
        w.restore(z)
        targets=[w.tick().clone() for _ in range(8)]
        expected=w.state()
    torch.cuda.current_stream().wait_stream(stream)
    w.restore(z)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out=w.tick()
    w.restore(z)
    for target in targets:
        graph.replay()
        assert torch.equal(out,target)
    assert all(torch.equal(getattr(w,k),v) for k,v in expected.items())
    w.restore(z)
    return graph,out


def settle(w,window,log):
    fixed,supported=membership(w.m,w.live)
    count=len(window)
    assert count>=500
    a=numpy(torch.stack(window[-500:]))
    stats=[]
    for j,name in enumerate(w.modes):
        mask=supported[j]&~fixed
        detached=~supported[j]
        x=a[:,j]
        def maximum(v,where):
            return float(np.linalg.norm(v[:,where],axis=-1).max(initial=0.))
        speed=maximum(x[...,3:6],mask)
        force=maximum(x[...,6:],mask)
        drift=maximum(x[...,:3]-x[:1,:,:3],mask)
        breaks=int(log[-500:,j,METRICS.index("new_breaks")].sum())
        stable=bool(mask.any() and speed<1.e-5 and force<1.e-4 and drift<1.e-5 and not breaks)
        stats.append(dict(mode=name,anchored=int(mask.sum()),detached=int(detached.sum()),
                          loose_speed=maximum(x[...,3:6],detached),speed=speed,force=force,drift=drift,
                          breaks=breaks,settled=stable))
    return stats


@torch.no_grad()
def execute(app,src,factor,end,modes=MODES):
    with timed("capture",len(modes),factor=factor):
        w=Glass(app,src,modes,factor)
        graph,out=capture(w)
    marks={300,420,500,1000,2000,5000,10000,20000,50000,end}
    tape=torch.empty((end-START,len(modes),len(METRICS)),device=w.m.device,dtype=torch.float64)
    early=[]
    saved={}
    tail=[]
    states={}
    with timed("integrate",len(modes),steps=end-START,factor=factor):
        for t in range(START+1,end+1):
            graph.replay()
            tape[t-START-1].copy_(out)
            if t<=300:
                early.append(w.x[0,:w.B].clone())
            if t in marks or (t-START)%20==0:
                saved[t]=w.x[:,:w.B].clone()
            if t>end-500:
                tail.append(torch.cat((w.x[:,:w.B],w.v[:,:w.B],w.forces[:,:w.B]),2))
    with timed("readback",len(modes),factor=factor):
        log=numpy(tape)
        check=numpy(torch.stack(early))
        err=float(np.abs(check-src["x"][161:301,:w.B]).max())
        a=METRICS.index
        if not np.isfinite(log).all():
            raise RuntimeError("non-finite trajectory")
        for k in ("invalid","dead_force","anchor_shift"):
            assert not log[:,:,a(k)].any(),k
        assert log[:,:,a("peak_power_defect")].max()<1.e-8
        assert (np.diff(log[:,:,a("breaks")],axis=0)>=0).all()
        if factor==1:
            assert err<1.e-4,err
            assert log[300-START-1,0,a("breaks")]==151
        initial=numpy(w.initial)
        stats=settle(w,tail,log)
        for j,row in enumerate(stats):
            row["initial_energy"]=float(initial[j])
            row["timeline"]={}
            for t in sorted(marks):
                if t>end:
                    continue
                r=log[:t-START,j]
                entry={key:float(r[:,i].sum() if key in TRANSITION else r[:,i].max() if key in PEAK else r[-1,i])
                       for i,key in enumerate(METRICS)}
                eq=entry["kinetic"]+entry["elastic"]-initial[j]-(entry["external"]+entry["dk"]-entry["viscous"]-entry["fracture"]+entry["defect"])
                assert abs(eq)<2.e-7,eq
                row["timeline"][str(t)]=entry
        save(RECEIPT/f"glass{factor}.npz",dict(log=log,names=np.array(METRICS),modes=np.array(modes),early=check,
             snapshots=torch.stack(list(saved.values())),dates=np.array(list(saved)),**w.state()))
        write(RECEIPT/f"glass{factor}.json",dict(factor=factor,end=end,material=src["materials"][0].tolist(),
              initial=initial.tolist(),error=err,graph_exact=8,source=INPUT,cases=stats))
        for j,z in enumerate(stats):
            print("UNLOAD",factor,z["mode"],"stable",z["settled"],"loose",z["detached"],"breaks",z["timeline"][str(end)]["breaks"],
                  "speed",z["speed"],"drift",z["drift"],"defect",z["timeline"][str(end)]["defect"],flush=True)
        print("REPLAY",factor,err,flush=True)


if __name__=="__main__":
    app=runtime()
    raw=source()
    if sys.argv[1]=="bench":
        execute(app,raw,1,1000)
    elif sys.argv[1]=="long":
        execute(app,raw,1,10000)
        for f in (2,4):
            execute(app,raw,f,10000,("release","fixed_k","reference","nonincreasing"))
    else:
        raise SystemExit("Choose bench or long")
