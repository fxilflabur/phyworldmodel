"""A causal measurement adapter for per-particle displacements and velocities."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal,Residual
from matter16 import specimen,lab,frame_basis
from volume13 import Chamber,DATES
from observer13 import extract,body_mean
from rig13 import raster

ARMS=("body","rigid","blocks","smooth","log","point","memoryless","visible","local")


def zero_center(m,x):
    return x-body_mean(m,x)[:,m.right.long()]


class LocalBasis:
    """The fitting basis is purely geometric and is fixed before observing motion."""
    def __init__(self,rig,initial):
        m=rig.mesh
        self.rig,self.m=rig,m
        self.axes=frame_basis(m,initial["x"])
        self.ref=m.ref
        self.n=len(self.axes)
        self.tables=[]
        for start,stop in ((0,150),(150,186)):
            q=m.ref[start:stop]
            x,y,z=(q*.55).unbind(1)
            t=torch.ones_like(x)
            poly=torch.stack((t,x,y,z,x*y,y*z,z*x,x*x,y*y,z*z),1)
            groups=(q[:,0]>0).float()*4+(q[:,1]>0).float()*2+(q[:,2]>0).float()
            sub=(groups[:,None]==torch.arange(8,device=m.device)).float()
            penalty=q.new_tensor([.01,.11,.11,.11,.43,.43,.43,.48,.48,.48])
            self.tables.append((start,stop,poly,sub,torch.diag(penalty),torch.eye(3,device=m.device)))
        self.diagonal=torch.eye(m.n,device=m.device,dtype=torch.bool)
        self.kind=m.right.float()

    def inspect(self,w,packet,previous,material):
        rig,m=self.rig,self.m
        residual,weight,flux,_=rig.read(w.x,packet)
        # Project a noiseless image of the current prediction to remove occlusion-induced centroid bias.
        rendered=raster(rig,w.x,packet.step)
        reference,expected,normal,_=rig.read(w.x,rendered)
        delta=residual-reference
        q=weight*expected/(1.+((flux-normal)*.38).square())
        delta=specimen(delta,self.axes)
        mean=(delta*q[...,None]).sum(1)/q.sum(1).clamp_min(.2)[...,None]
        diff=(mean[:,None]-delta).square().sum(-1)
        q=q/(1.+diff/.0009)
        raw=(delta*q[...,None]).sum(1)/q.sum(1).clamp_min(.25)[...,None]
        conf=q.sum(1).clamp_max(1.)
        x=w.x.new_zeros(self.n,m.n,3)
        mask=w.x.new_zeros(self.n,m.n)
        x[:,rig.surface]=raw
        mask[:,rig.surface]=conf
        packed=w.x.new_zeros(self.n,m.n,3,4)
        packed[:,rig.surface]=torch.cat((delta*32.,q[...,None]),-1).transpose(1,2)
        relative=specimen(zero_center(m,w.x),self.axes)
        velocity=specimen(zero_center(m,w.v),self.axes)
        banks=[]
        shifts=[]
        for start,stop,poly,sub,penalty,eye in self.tables:
            z=x[:,start:stop]
            p=relative[:,start:stop]
            valid=mask[:,start:stop,None]
            den=valid.sum(1,keepdim=True).clamp_min(1.)
            def centered(v):
                return v-(v*valid).sum(1,keepdim=True)/den
            err=centered(z)
            axis=centered(p)
            moment=(axis*valid).transpose(1,2)@axis
            inertia=(moment.diagonal(dim1=1,dim2=2).sum(-1)+.12)[:,None,None]*eye-moment
            rhs=(torch.linalg.cross(axis,err)*valid).sum(1)
            omega=torch.linalg.solve_ex(inertia,rhs).result.clamp(-.16,.16)
            rot=torch.linalg.cross(omega[:,None].expand_as(p),p)
            coeff=torch.linalg.solve_ex(poly.T@(poly*valid)+penalty,poly.T@(z*valid)).result
            modal=poly@coeff
            modal=modal-modal.mean(1,keepdim=True)
            cells=(sub.T@(err*valid))/(sub.T@valid).clamp_min(.5)
            block=sub@cells
            block=block-block.mean(1,keepdim=True)
            direct=modal+(err-modal)*valid
            direct=direct-direct.mean(1,keepdim=True)
            available=(valid.sum(1,keepdim=True)>=3.).float()
            bumps=torch.cat((rot,modal,direct,block),-1)*available
            banks.append(bumps)
            shifts.append(available.expand(-1,stop-start,-1))
        basis=torch.cat(banks,1)
        use=torch.cat(shifts,1)
        live=w.live
        src=m.neighborhood(torch.ones_like(w.first),live)
        const=lambda a:torch.full_like(mask,a)
        physical=torch.cat(((self.ref*.5)[None].expand(self.n,-1,-1),(relative-self.ref)*6.,velocity*2.5,
                            basis*30.,torch.stack((mask,self.kind.expand_as(mask),material,
                            (1.-src)*3.,const(packet.step/96.),const(.01*(packet.step-previous)),
                            (w.hit<=w.step)[:,None].expand_as(mask).float(),use.squeeze(-1)),-1)),-1)
        return dict(node=physical.clamp(-7.,7.),camera=packed.clamp(-6.,6.),live=live,
                    basis=basis,eligible=use,mask=mask)


class LocalAttention(nn.Module):
    """Attention is masked by the current structural graph, not by the intact lattice."""
    def __init__(self,width=48):
        super().__init__()
        self.qkv=nn.Linear(width,width*3)
        self.norm=nn.LayerNorm(width)
        self.post=Residual(width)

    def forward(self,x,mask):
        b,n,c=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,n,3,c//8,8).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None])
        return self.post(x,y.transpose(1,2).reshape(b,n,c))


class LocalTransformer(nn.Module):
    """Camera tokens at individual nodes, temporal transformer, then live-neighbor propagation."""
    def __init__(self,m):
        super().__init__()
        self.embed=nn.Linear(4,16)
        self.read=nn.Linear(29,16)
        self.norm=nn.LayerNorm(16)
        self.kv=nn.Linear(16,32)
        self.post=Residual(16)
        self.time=Temporal(45,48,4)
        self.layers=nn.ModuleList([LocalAttention(),LocalAttention()])
        self.out=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,12))
        nn.init.normal_(self.out[-1].weight,std=.006)
        nn.init.zeros_(self.out[-1].bias)
        # Index 0 is a non-edge, 1 the self token and 2+ a structural bond.
        amap=torch.zeros((m.n,m.n),device=m.device,dtype=torch.long)
        edge=torch.arange(m.e,device=m.device)+2
        amap[m.a,m.b]=edge
        amap[m.b,m.a]=edge
        amap.fill_diagonal_(1)
        self.register_buffer("adj",amap,persistent=False)

    def forward(self,state,camera,live):
        w=camera[...,3:4]>0.
        q=self.read(state)
        k,v=self.kv(self.norm(self.embed(camera))).view(*camera.shape[:-1],2,2,8).unbind(-3)
        score=(k*q.reshape(*q.shape[:-1],1,2,8)).float().sum(-1)*.353553
        weight=score.masked_fill(~w,-1e6).softmax(-2)*w
        context=(v*weight[...,None]).sum(-3).flatten(-2)
        a=self.post(q,context.to(q.dtype))
        merged=torch.cat((state,a.float()),-1)
        h=self.time(merged)
        bit=torch.cat((torch.zeros_like(live[:,:1]),torch.ones_like(live[:,:1]),live),1)
        mask=bit[:,self.adj]
        for layer in self.layers:
            h=layer(h,mask)
        params=self.out(h).float()
        now=state[:,:,-1]
        r,poly,direct=(now[...,9:18]/30.).split(3,-1)
        dt=now[...,26:27].clamp_min(.08)
        # Separate physical scales for rotation, bending and more localized motion.
        gains=params[...,:6].sigmoid()
        x=r*(.5+gains[...,0:1])+(poly-r)*gains[...,1:2]+(direct-poly)*gains[...,2:3]+.02*params[...,6:9].tanh()
        v=(r*gains[...,3:4]+(poly-r)*gains[...,4:5]+(direct-poly)*gains[...,5:6])/dt+.12*params[...,9:12].tanh()
        return torch.cat((x,v),-1)*now[...,28:29]

def context(records,static=False):
    seq=[records[-1]] if static else records[-4:]
    pad=[seq[0]]*(4-len(seq))+seq
    return tuple(torch.stack([v[k] for v in pad],2) for k in ("node","camera"))


class PerNode:
    """State correction is committed at packet arrival; truth is not a member of the stream."""
    def __init__(self,rig,world,prior,body,model,material,arm="local",setting=(1.,1.),retain=False):
        if arm not in ARMS or world.net is None:
            raise ValueError("Need a predictive world and an observer policy")
        self.frame0=LocalBasis(rig,prior)
        self.rig,self.w,self.m=rig,world,rig.mesh
        self.global_model=body
        self.net=model
        self.material=material
        self.arm=arm
        self.setting=setting
        self.last=0
        self.records=[]
        self.history=[]
        self.changes=[]
        self.retained=[]
        self.keep=retain
        self.done=False

    def frame(self,packet):
        t=packet.step
        if self.done or t not in DATES or t<=self.last:
            raise ValueError("Arrival must be causal")
        m=self.m
        w=self.w
        packet.check(len(w.x),w.x.device)
        w.advance(t)
        features,count=extract(self.rig,w.x,w.v,t,self.last,w.hit,packet,"multi",1)
        self.history.append(features)
        global_change,_=self.global_model(torch.stack(self.history,1))
        can_move=torch.stack((w.hit<=t,torch.ones_like(w.hit,dtype=torch.bool)),1)
        global_change=global_change[:,-1]*can_move[...,None]
        dx=global_change[...,:3].clamp(-.22,.22)[:,m.right.long()]
        dv=global_change[...,3:].clamp(-.4,.4)[:,m.right.long()]
        local=torch.zeros_like(torch.cat((w.x,w.v),-1))
        seen=w.x.new_zeros(len(w.x),m.n)
        if self.arm!="body":
            observation=self.frame0.inspect(w,packet,self.last,self.material)
            seen=observation["mask"]
            self.records.append(observation)
            if self.keep:
                self.retained.append(dict(x=w.x,v=w.v,node=observation["node"],camera=observation["camera"],live=w.live))
            if t>32:
                if self.arm in ("rigid","blocks","smooth"):
                    r,p,d,c=observation["basis"].split(3,-1)
                    anchor={"rigid":r,"blocks":c,"smooth":(.85*p+.15*d)}[self.arm]
                    local=torch.cat((anchor,anchor/(.01*(t-self.last))),-1)
                else:
                    z,a=context(self.records,self.arm=="memoryless")
                    local=self.net(z,a,w.live)
                    if self.arm=="visible":
                        local=local*(seen>0)[...,None]
                lx,lv=local.split(3,-1)
                lx=zero_center(m,(lx*self.setting[0]).clamp(-.12,.12))
                lv=zero_center(m,(lv*self.setting[1]).clamp(-.5,.5))
                local=torch.cat((lab(lx,self.frame0.axes),lab(lv,self.frame0.axes)),-1)
                if self.arm!="log":
                    dx=dx+local[...,:3]
                    dv=dv+local[...,3:]
        self.changes.append((t,local,seen))
        w.assimilate(dx,dv)
        self.last=t

    def finish(self):
        if self.done:
            raise ValueError("Already completed")
        self.done=True
        y=self.w.finish()
        if self.changes:
            y.update(dates=[q[0] for q in self.changes],local=torch.stack([q[1] for q in self.changes],1),
                     quality=torch.stack([q[2] for q in self.changes],1))
        return y


@torch.no_grad()
def run15(rig,net,body,field,prior,images,arm,setting=(1.,1.),retain=False):
    w=Chamber(rig.mesh,prior,net)
    stream=PerNode(rig,w,prior,body,field,prior["category"].float(),arm,setting,retain)
    for packet in images:
        stream.frame(packet)
    result=stream.finish()
    if retain:
        result["training"]=stream.retained
    return result
