"""A measured zero, an unmeasured value, and an observed increase are distinct inputs."""
import torch
from transformer4 import FullTransformer,FULL
from physics4 import LAGS

TAGS=("gap","none")
ARMS=("fill","mark")


def observed_prefix(view,tag):
    obs,action=view
    assert tag in ("full",*TAGS) and obs["x"].size(1)==33
    if tag=="full":
        return view
    steps=torch.arange(33,device=obs["x"].device)*4
    first=obs["first"]
    # Do not even take a view of post-cutoff measured damage when constructing the imputed part.
    if tag=="gap":
        early=obs["damage"][:,:20]
        late=torch.where(first[:,None]>steps[None,20:,None],early[:,19:20],1.)
        d=torch.cat((early,late),1)
    else:
        d=(first[:,None]<=steps[None,:,None]).to(obs["damage"].dtype)
    return dict(x=obs["x"],first=first,damage=d),action


def mark(material,base,missing):
    # Channel 4 (or 5 in the static projection) normally holds 0/1 for measured damage gain.
    assert len(LAGS)==8
    mat=material.clone()
    mat[:,:,:,4]=torch.where(missing[:,None,:],-1.,mat[:,:,:,4])
    initial=base.clone()
    initial[:,:,5]=torch.where(missing[:,-1,None],-1.,initial[:,:,5])
    return mat,initial


def replace_features(material,base,early,gap,marked):
    # The first material token is frame 17 and is visible for GAP. All other tokens start at 21.
    flags=torch.arange(len(LAGS),device=material.device)[None,:]>0
    missing=(~gap[:,None])|flags
    last=torch.where(gap[:,None],early[:,:,2],0.)
    z=material.clone()
    z[:,:,:,2]=torch.where(missing[:,None,:],last[:,:,None],z[:,:,:,2])
    z[:,:,:,3:]=torch.where(missing[:,None,:,None],0.,z[:,:,:,3:])
    a=base.clone()
    a[:,:,2]=last
    a[:,:,3:6]=0.
    return mark(z,a,missing) if marked else (z,a)


class SensorTransformer(FullTransformer):
    """Deploy the unchanged neural architecture with the availability code in measurement features."""
    def __init__(self):
        super().__init__("C")
        self.observation="none"

    def encode_prefix(self,material,access=FULL):
        assert self.observation in TAGS
        obs=material.clone()
        start=1 if self.observation=="gap" else 0
        obs[:,:,start:,4]=-1.
        return super().encode_prefix(obs,access)

    def transition(self,m,time,mat,initial,node,edge,active,root,access=FULL):
        measured=initial.clone()
        measured[:,:,5]=-1.
        return super().transition(m,time,mat,measured,node,edge,active,root,access)
