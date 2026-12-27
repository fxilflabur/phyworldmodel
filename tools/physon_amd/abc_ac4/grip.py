"""Public controls and nominal geometry, no material realization or reference labels."""
import math,torch
from plate import Plate

PAIRS=tuple((i,j) for i in range(6) for j in range(6) if i!=j)
PATHS=((-1,-1),)+tuple((i,-1) for i in range(6))+PAIRS
LEVELS=(.026,.041,.058,.076)
EXTRA=(.019,.0335,.0495,.066)
COMMANDS=tuple((i,a) for levels in (LEVELS,EXTRA) for i in range(4) for a in levels)
ACTIONS=len(COMMANDS)
WAVE=(.26,.52,.77,1.,.72,.38,0.)
STEPS=160
AMP=.016


class Rig(Plate):
    def __init__(self,width):
        super().__init__(width)
        col=self.ref[:,0]+(width-1)/2
        self.zone=(col*4/width).long()
        self.ez=((self.mids[:,0]+width/2)*4/width).long().clamp(0,3)
        self.eb=torch.nn.functional.one_hot(self.ez,4).float()
        self.nb=torch.nn.functional.one_hot(self.zone,4).float()
        self.tz=self.top[:,None].float()*self.nb/(width/4)
        self.sz=(~self.anchors.flatten())[:,None].float()*self.nb/(6*width/4)
        # The same total imposed displacement and travel for every probe, including the blends.
        a=.12+.88*self.nb.T
        b=torch.cat([a,(a[0:1]+a[1:2])*.5,(a[2:3]+a[3:4])*.5])
        self.grip=b[...,None]*self.axis
        self.control=a[...,None]*self.axis
        self.level=torch.tensor([v for i,v in COMMANDS],device=self.device)
        self.reg=torch.tensor([i for i,v in COMMANDS],device=self.device)
        # The first sixteen actions remain bitwise C3 commands. The sixteen new ones
        # shift the load centroid, tilt the direction, and change the ramp duration.
        mix=(.13,.24,.18,.095)
        fractions=(.74,.86,1.16,.93)
        angle=(-.13,.075,.11,-.065)
        self.shapes=self.control[self.reg]*self.level[:,None,None]
        self.span=self.level.new_ones(len(self.level))
        for i in range(16,ACTIONS):
            zone=(i//4)%4
            j=i%4
            side=zone+(1 if zone in (0,2) else -1)
            pattern=(1.-mix[j])*a[zone]+mix[j]*a[side]
            axis=self.axis.clone()
            axis[:,0]=axis[:,1]*math.sin(angle[j])
            axis[:,1]*=math.cos(angle[j])
            self.shapes[i]=self.level[i]*pattern[:,None]*axis
            self.span[i]=fractions[j]
        self.paths=torch.tensor(PATHS,device=self.device)
        self.phase=(1-torch.cos(math.pi*torch.arange(STEPS+1,device=self.device)/STEPS))*.5


    def ramps(self,steps):
        t=torch.arange(steps+1,device=self.device)/steps
        # Smooth power warps preserve the endpoint, changing the effective rise time.
        base=(1.-torch.cos(math.pi*t))*.5
        extra=(1.-torch.cos(math.pi*t[None].pow(self.span[16:,None])))*.5
        return torch.cat([base[None].expand(16,-1),extra],0)


def wide(split):
    return split in ("place","both","novel","widebench")


def geometries():
    return [(w,g,h,d) for w in (8,12) for g in (-1,1,-2,0,2)
            for h in (range(1,4) if abs(g)==1 else range(3,6)) for d in (-1,1)]


def public_key(geo):
    gap,notch,side,width=geo.T
    tasks=torch.stack((8*width,2*gap,4*notch*width,side),1).round().long()
    entries=tasks.new_tensor(geometries())
    ok=(tasks[:,None]==entries[None]).all(-1)
    assert (ok.sum(1)==1).all()
    return ok.long().argmax(1)
