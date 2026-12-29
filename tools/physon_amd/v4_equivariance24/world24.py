"""Permutation-equivariant composition, contact, continuation, and physical state for FT24."""
import torch
import copy,weakref
_DOUBLE=weakref.WeakKeyDictionary()
from torch.nn import functional as F
from volume13 import Chamber
from bodies10 import truth_table
from grid19 import sample
from probe16 import PULSE,MAG
from matter16 import lab,specimen
from memory22 import DYNAMIC,T,drive,jump,clone_state
from transfer20 import checksum
from env24 import numpy

PUBLIC={"x","v","materials","shell","mass"}
END=160


def validate(m,p):
    if set(p)!=PUBLIC:
        raise ValueError("Public pose, motion, mass, two attributes per material, and visible classes only")
    n,k=len(p["x"]),p["materials"].size(1)
    if not 1<=k<=32 or n<1:
        raise ValueError("Invalid cardinality")
    for key,shape in dict(x=(n,m.n,3),v=(n,m.n,3),mass=(n,m.n),materials=(n,k,2),shell=(n,m.n)).items():
        u=p[key]
        if u.shape!=shape or u.device!=m.device or not torch.isfinite(u).all():
            raise ValueError("Invalid "+key)
        if u.dtype!=(torch.long if key=="shell" else torch.float32):
            raise ValueError("Incorrect dtype "+key)
    z=p["shell"]
    if not ((z[:,m.core]==-1).all() and ((z[:,~m.mask]>=0)&(z[:,~m.mask]<k)).all()):
        raise ValueError("Do not supply internal class identifiers")
    if not (p["mass"]==1.18).all() or p["materials"].min()<0 or p["materials"].max()>1:
        raise ValueError("Invalid descriptors or mass")
    basis=m.axes(p)
    if not torch.allclose(basis@basis.transpose(1,2),torch.eye(3,device=m.device)[None],rtol=1.e-5,atol=1.e-5):
        raise ValueError("Invalid reference frame")


def relabel(p,perm):
    # perm[b,m] is the OLD ID occupying slot m of the new table, independently per batch row.
    n,k=p["materials"].shape[:2]
    if perm.shape!=(n,k) or perm.dtype!=torch.long or not torch.equal(perm.sort(1).values,torch.arange(k,device=perm.device)[None].expand(n,-1)):
        raise ValueError("Non-bijective encoding")
    inv=perm.argsort(1)
    shell=p["shell"]
    return dict(p,materials=p["materials"].gather(1,perm[...,None].expand(-1,-1,2)),
                shell=torch.where(shell<0,-1,inv.gather(1,shell.clamp_min(0))))


def move_mass(prob,perm):
    return prob.gather(2,perm[:,None].expand(-1,prob.size(1),-1))


def endpoint_pair(model,x):
    """Identical FT10C weights. Only evaluate the requested pair, grouping the two endpoint sums first."""
    if model.material not in _DOUBLE:
        if model.training or any(p.requires_grad for p in model.material.parameters()):
            raise ValueError("The constitutive encoder must be frozen")
        _DOUBLE[model.material]=copy.deepcopy(model.material).double()
    block=_DOUBLE[model.material]
    x=x.double()
    a,b=x.unbind(1)
    token=block.pair(torch.cat(((a+b)*.5,(a-b).abs()),-1))
    two=block.endpoint(x)
    tokens=torch.cat((two,token[:,None]),1)
    k,v=block.kv(block.norm(tokens)).view(len(a),3,2,4,8).unbind(2)
    q=block.q(block.norm(token)).reshape(len(a),1,4,8)
    score=(q*k).sum(-1).double()*(8.**-.5)
    ex=(score-score.amax(1,keepdim=True)).exp()
    e0,e1,e2=ex.unbind(1)
    norm=(e0+e1)+e2
    left,right,center=(v.double()*ex[...,None]).unbind(1)
    summary=(((left+right)+center)/norm[...,None]).flatten(1)
    out=block.read(block.post(token,summary)).sigmoid()
    return torch.stack((12.+50.*out[:,0],.03+.115*out[:,1],100.+200.*out[:,2],
                        2.+6.*out[:,3],.10+.70*out[:,4]),-1).float()


def pairs(desc,model):
    """All K(K+1)/2 distinct unordered queries share the original learned material-pair Transformer."""
    b,k,_=desc.shape
    i,j=torch.triu_indices(k,k,device=desc.device)
    x=torch.stack((desc[:,i],desc[:,j]),2).flatten(0,1)
    y=(truth_table(x)[:,1] if model is None else endpoint_pair(model,x)).view(b,-1,5)
    ix=torch.arange(k,device=desc.device)
    lo=torch.minimum(ix[None],ix[:,None])
    hi=torch.maximum(ix[None],ix[:,None])
    lookup=lo*k-lo*(lo+1)//2+hi
    return y[:,lookup]


def combine(left,right,table):
    """Maximal matching on diagonal, independent residual coupling. No material order or ranking."""
    shared=torch.minimum(left,right)
    residual=(left-shared)
    other=(right-shared)
    mass=.5*(residual.double().sum(-1)+other.double().sum(-1))
    # If mass is zero the numerator is zero too. Never assign it to a privileged class.
    r=residual[...,None]*other[...,None,:]
    outer=r.double()/mass.clamp_min(1.e-30)[...,None,None]
    weights=outer+torch.diag_embed(shared.double())
    b,n,k=left.shape
    # Dynamic order of accumulation must not change FP32 threshold decisions.
    return torch.bmm(weights.reshape(b,n,k*k),table.double().reshape(b,k*k,-1)).float()


def composition(m,p,prob):
    b,k=p["materials"].shape[:2]
    if prob.shape!=(b,len(m.core),k) or prob.dtype!=torch.float32 or prob.device!=m.device:
        raise ValueError("Expected one simplex per hidden node")
    if not (torch.isfinite(prob).all() and (prob>=0.).all() and (prob.double().sum(2)-1.).abs().max()<2.e-6):
        raise ValueError("Not a probability simplex")
    all_nodes=torch.zeros(b,m.n,k,device=m.device)
    all_nodes.scatter_(2,p["shell"].clamp_min(0)[...,None],1.)
    all_nodes[:,m.core]=prob
    return all_nodes


def coefficients(m,p,prob,table,contact=True):
    nodes=composition(m,p,prob)
    mat=combine(nodes[:,m.a],nodes[:,m.b],table)
    if not contact:
        return mat
    # The impactor has public pure labels. Use the actual composition of the other endpoint,
    # including when fracture exposes the interior. Never default hidden nodes to class zero.
    b,k=table.shape[:2]
    kernel=table[...,2:4].double().reshape(b,k,k*2)
    all_pairs=torch.bmm(nodes.double(),kernel).reshape(b,m.n,k,2)
    c=all_pairs[torch.arange(b,device=m.device)[:,None],m.i,p["shell"][:,m.j]].float()
    return mat,c[...,0],c[...,1]


class Mixture(Chamber):
    """The parent stepper consumes coefficients. No binary layout assumptions cross this initializer."""
    def __init__(self,m,p,model,prob,gaps,table=None):
        validate(m,p)
        self.m,self.net=m,model
        self.x,self.v=p["x"].clone(),p["v"].clone()
        self.mass=p["mass"]
        self.init=self.kin()
        self.p0,self.l0=self.p(),self.l()
        self.paid_p=torch.zeros_like(self.p0)
        self.paid_l=torch.zeros_like(self.l0)
        self.net_kin=torch.zeros_like(self.init)
        self.work=torch.zeros_like(self.init)
        self.scale=(self.mass*self.v.norm(dim=-1)).sum(1).clamp_min(1.)
        self.span=self.x.norm(dim=-1).amax(1)
        self.coeff=pairs(p["materials"],model) if table is None else table
        self.mat,self.spring,self.damping=coefficients(m,p,prob,self.coeff)
        if gaps.dtype!=torch.bool or gaps.shape!=(len(self.x),len(m.edges)):
            raise ValueError("Expected missing internal edges only")
        self.live=torch.ones(len(self.x),m.e,device=m.device,dtype=torch.bool)
        self.live[:,m.edges]=~gaps
        self.first=self.live.float()*(END+1.)
        self.hit=self.x.new_full((len(self.x),),END+1.)
        self.gap=torch.zeros_like(self.hit)
        self.impulse=torch.zeros_like(self.hit)
        self.res=self.x.new_zeros(6)
        self.fault=torch.zeros(6,dtype=torch.long,device=m.device)
        self.neighbors=None
        self.step=0
        self.frames={}
        self.mark()
        self.events=[]
        self.trace=[]
        self.lastforce=None


def expand_row(d,n):
    return {k:v.repeat_interleave(n,0) for k,v in d.items()}


def probe(m,p,model,hidden=None):
    if (hidden is None)==(model is None):
        raise ValueError("A measurement source and a model are mutually exclusive")
    b,k=p["materials"].shape[:2]
    q=expand_row(p,3)
    speed=m.ref.new_zeros(3,m.n,3)
    for i in range(3):
        x=m.ref[:m.bound]
        edge=x[:,i].abs()==x[:,i].abs().max()
        speed[i,:m.bound,i]=-x[:,i].sign()*edge*MAG
        speed[i,:m.bound,(i+1)%3]=speed[i,:m.bound,i]*x[:,(i+2)%3]*.29
    q["v"]=lab(speed.repeat(b,1,1),m.axes(q))
    if hidden is None:
        prob=m.ref.new_full((b*3,len(m.core),k),1./k)
        gaps=torch.zeros((b*3,len(m.edges)),device=m.device,dtype=torch.bool)
    else:
        prob=hidden["prob"].repeat_interleave(3,0)
        gaps=hidden["absent"].repeat_interleave(3,0)
    w=Mixture(m,q,model,prob,gaps)
    w.advance(96)
    if w.fault.any() or w.impulse.any() or w.res.max()>2.e-5 or ((w.first>0)&(w.first<=96)).any():
        raise RuntimeError("Probe changed topology, contacted or failed the physics check")
    return torch.stack([w.frames[t][0] for t in PULSE],1),w.res


def observe(m,rig,p,model,images,twins=False):
    if len(images)!=4 or tuple(im.step for im in images)!=PULSE or model is None:
        raise ValueError("Only four chronological view packets are accepted")
    b=len(p["x"])
    if twins and (b%2 or any(not torch.equal(u[::2],u[1::2]) for u in p.values())):
        raise ValueError("Nominal reuse requires physically identical public inputs")
    nominal,_=probe(m,{k:v[::2].contiguous() for k,v in p.items()} if twins else p,model)
    if twins:
        nominal=nominal.reshape(-1,3,4,m.n,3).repeat_interleave(2,0).flatten(0,1)
    tape=[]
    n=len(m.faces)
    for j,frame in enumerate(images):
        frame.check(3*b,m.device)
        dy,q=sample(rig,nominal[:,j].contiguous(),frame,n)
        uv=specimen(dy.reshape(b,3,n,3),m.axes(p))
        tape.append(torch.cat((uv,q.reshape(b,3,n,1)),3))
    return torch.stack(tape,2).permute(0,3,1,2,4).contiguous()


class Witness:
    def __init__(self,mesh):
        self.base=mesh
        self.vectors=[]
    def __getattr__(self,k):
        return getattr(self.base,k)
    def scatter(self,v,i,j):
        if i is self.base.a:
            self.vectors.append(v)
        return self.base.scatter(v,i,j)


def simulate(m,p,net,z,record=False,cutpoint=False):
    w=Mixture(m,p,net,z["prob"],z["absent"])
    if record:
        w.m=Witness(m)
    w.advance(T)
    before=clone_state(w) if cutpoint else None
    for step,v in drive(m,p).items():
        if w.step!=step:
            w.advance(step)
        jump(w,v)
    y=w.finish()
    if record:
        force=torch.stack(w.m.vectors,1)
        assert force.size(1)==160
        assert not ((y["first"][:,None]<=torch.arange(160,device=m.device)[None,:,None])&(force!=0).any(-1)).any()
        y["force"]=force
    if cutpoint:
        y["state"]=before
    return y


def restore(m,p,net,z,state):
    if set(state)!=set(DYNAMIC) or net is None:
        raise ValueError("Checkpoint fields or model invalid")
    w=Mixture(m,p,net,z["prob"],z["absent"])
    if not (torch.equal(w.first==0,state["first"]==0) and torch.equal(state["first"]>T,state["live"])):
        raise ValueError("Restored topology is inconsistent")
    if not (((state["first"]<=T)|(state["first"]==END+1.)).all() and state["neighbors"].shape==(len(w.x),m.e,4,5)):
        raise ValueError("Invalid event time or history")
    for k,v in state.items():
        if not v.isfinite().all():
            raise ValueError("Non-finite checkpoint")
        setattr(w,k,v.clone())
    w.frames={}
    w.step=T
    w.mark()
    from memory22 import suffix
    return suffix(m,w,drive(m,p))
