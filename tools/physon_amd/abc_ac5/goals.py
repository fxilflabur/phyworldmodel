"""Public 3-D goal specification and action prices. Single score for all estimators."""
import torch
import torch.nn.functional as F

GOALS=tuple((mode,level,price) for mode in range(5) for level in (.55,1.15) for price in (.10,.40))
G=len(GOALS)
SCALES=(.26,.18,.13,.21,.40)


def queries(device):
    v=torch.tensor(GOALS,device=device)
    return torch.cat([F.one_hot(v[:,0].long(),5).float(),v[:,1:]],1)


def motion(y):
    # Axial transport, transverse bending rate, angular twist, axial compression, end-face shear.
    return torch.stack((y[...,0],-y[...,6],y[...,2],-y[...,3],y[...,4]),-1)/y.new_tensor(SCALES)


def objective(y,query):
    # y [specimens, actions, output]; query [goals, 7].
    normalized=motion(y)
    target=query[:,5]
    selected=(normalized[:,None]*query[None,:,None,:5]).sum(-1)
    error=(selected-target[None,:,None]).abs()
    undesired=(normalized.abs()[:,None]*(1.-query[None,:,None,:5])).mean(-1)
    structural=y[:,None,:,10].expand(-1,len(query),-1)
    damage=query[None,:,None,6]*structural/.05
    return dict(total=error+.12*undesired+damage,track=error,side=.12*undesired,damage=damage,
                fraction=structural,quantity=selected,success=((error<=.24)&(structural<=.05)).float())


def scaled(y):
    return (y/y.new_tensor([.26,.05,.13,.21,.40,.45,.18,.55,.32,.42,.05,.12,.50,60.,.34])[:y.shape[-1]]).clamp(-5.,5.)
