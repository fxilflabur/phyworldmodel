"""Independent dimensionless notched lattice. Histories are imposed; the probe has a free interior."""
import math
import torch
import numpy as np
from trial import rng

H=32
DEFAULT=256
DURATION=10.24
TAGS=("hold","one","reorder","six","west","east")

TOL=32*torch.finfo(torch.float32).eps


class Plate:
    def __init__(self,width=8,device="cuda"):
        self.width=width
        assert width in (8,12)
        self.device=device
        grid=np.array([(x,y) for x in range(width) for y in range(8)],dtype=np.float32)
        idx=np.arange(8*width).reshape(width//4,4,2,4).transpose(0,2,1,3).reshape(-1,16)
        dist=np.linalg.norm(grid[:,None]-grid[None,:],axis=-1)
        a,b=np.where(np.triu((dist>0)&(dist<1.5),1))
        def ts(x):return torch.as_tensor(x,device=device)
        self.ref=ts(grid-np.array([(width-1)/2,3.5],np.float32))
        self.s,self.d=ts(a),ts(b)
        self.n,self.e=8*width,len(a)
        self.rest=ts(dist[a,b])
        self.u0=(self.ref[self.d]-self.ref[self.s])/self.rest[:,None]
        self.block=ts(idx)
        self.reorder=self.block.flatten().argsort()
        conn=[[] for _ in range(self.n)]
        for i,(x,y) in enumerate(zip(a,b)):
            conn[x].append(i);conn[y].append(i)
        inf=ts(np.array([row+[self.e]*(8-len(row)) for row in conn]))
        self.safe_inc=inf.clamp_max(self.e-1)
        self.slot_ok=inf<self.e
        ids=ts(np.arange(self.n))[:,None]
        self.neighbors4=torch.where(self.slot_ok,self.s[self.safe_inc]+self.d[self.safe_inc]-ids,ids)
        self.anchors=(self.ref[:,1].abs()==3.5)[None,:,None]
        self.axis=torch.stack((self.ref[:,0]*0,self.ref[:,1]),1)
        self.top=self.ref[:,1]==3.5
        self.conn=ts(np.eye(self.n,dtype=np.float32)[a]-np.eye(self.n,dtype=np.float32)[b])
        self.mids=(self.ref[self.s]+self.ref[self.d])*.5
        self.eye=torch.eye(self.n,device=device)
        self.blocks=ts(idx[:, :,None]*self.n+idx[:,None,:])

    def geometry(self,x):
        d=x[:,self.d]-x[:,self.s]
        length=d.norm(dim=-1).clamp_min(1e-7)
        return (length-self.rest)/self.rest,d/length[...,None]

    def graph(self,live):
        # Fixed during the observation window, restricted to surviving intra-cell paths.
        x=self.eye.expand(len(live),-1,-1).clone()
        x[:,self.s,self.d]=live.float()
        x[:,self.d,self.s]=live.float()
        g=x.flatten(1)[:,self.blocks].reshape(-1,16,16)
        for _ in range(4):g=torch.bmm(g,g).clamp_max(1.)
        rep=g.argmax(-1).view(-1,len(self.block),16)
        return self.block[None].expand(len(x),-1,-1).gather(-1,rep).flatten(1)[:,self.reorder]

    def scatter(self,pair):
        return self.conn.T@pair
