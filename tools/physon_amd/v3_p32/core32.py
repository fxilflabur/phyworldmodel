"""P3.2 constants, immutable low-level geometry and grouped datasets."""
from pathlib import Path
import os
import sys
from datetime import datetime,timezone
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
for name,sub in [("P0","v3_p0"),("P1","v3_p1"),("P2","v3_p2"),("P31","v3_p31")]:
    if name not in os.environ:
        sys.path.append(str(HERE.parent/sub))
from common import W,S,ROOT,SEEDS,pack,read_json,save_json,digest,now,cpu_state

P31=Path(os.environ.get("P31",HERE.parent/"v3_p31"))
S31=Path(os.environ.get("S31",S.parent/"amd_v03_p31_20261226"))
RECORDS=W/"records"
P31_LOCK="f11b14ff8b3d356898bccca7d958d2f832203dd5dbf4f3e23e1808f4d81bd507"
SOLVER_HASH="9c4fa199e7d29336453d9071aaa3b7bfedfd64d2c5ff434830db28e3699adfec"
STEMS=("R","D","T")
GROUPS=("fit","dev","cal","release","test")
COUNTS=(512,64,64,64,320)
STARTS=(1120000,1130000,1140000,1150000,1190000)
CUM=(0,512,576,640,704,1024)
DT=.03
E=15130
N=1600
B=16
FSTEP=4
TMAX=256
EARLY=76
LATE=128
CAND=tuple(a+str(s) for a in STEMS for s in SEEDS)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def group_for(j):
    group=next(g for g in range(5) if CUM[g]<=j*64<CUM[g+1])
    return GROUPS[group],j*64-CUM[group]


def path_for(group,offset):
    return S/f"data/{group}_{offset:04d}.pt"


def shards(group):
    for start in range(0,COUNTS[GROUPS.index(group)],B):
        yield path_for(group,start)


def store(path,obj):
    with path.open("xb") as stream:
        torch.save(obj,stream)


def load_part(f,device="cuda",keep=None):
    z=pack(f)
    return {k:v.to(device) for k,v in z.items() if keep is None or k in keep}


def utc_job(phase,arm,seed):
    return read_json(RECORDS/f"{phase}/{arm}_{seed}.json")["result"]


class Mesh:
    """Exactly one undirected id per bond, plus fixed incidence and local reachability indices."""
    def __init__(self,device="cuda",raw=None):
        if raw is None:
            with np.load(ROOT/"amd_v03_p0/data_v4/scene_0000.npz") as z:
                raw={k:z[k] for k in ("x0","src","dst","rest")}
        self.device=torch.device(device)
        def arr(x):
            return torch.as_tensor(x,device=self.device)
        self.x0=arr(raw["x0"]).float()
        self.ref=self.x0-self.x0.mean(0)
        self.s,self.d=arr(raw["src"]).long(),arr(raw["dst"]).long()
        self.rest=arr(raw["rest"]).float()
        self.n,self.e=len(self.ref),len(self.s)
        assert self.n==N and self.e==E
        s,d=self.s.cpu().numpy(),self.d.cpu().numpy()
        assert (s<d).all() and np.unique(s*N+d).size==E
        index=np.arange(N).reshape(10,4,10,4).transpose(0,2,1,3).reshape(100,16)
        self.block=arr(index)
        blockid=np.argsort(index.ravel())//16
        self.parent=arr(blockid)
        self.intra=arr(blockid[s]==blockid[d])
        self.cross=torch.where(~self.intra)[0]
        self.inner=torch.where(self.intra)[0]
        self.owner=arr(np.minimum(blockid[s],blockid[d]))
        edge_map={(int(a),int(b)):u for u,(a,b) in enumerate(zip(s,d))}
        pairs=[(i,j) for i in range(16) for j in range(i+1,16) if (index[0,i],index[0,j]) in edge_map]
        assert len(pairs)==82
        self.inside=arr(np.array([[edge_map[int(idx[i]),int(idx[j])] for i,j in pairs] for idx in index]))
        self.ai=arr([i for i,j in pairs])
        self.aj=arr([j for i,j in pairs])
        self.eye=arr(np.eye(16,dtype=np.float32))
        touch=[[] for i in range(N)]
        for u,(i,j) in enumerate(zip(s,d)):
            touch[i].append(u)
            touch[j].append(u)
        self.degree=arr([len(row) for row in touch]).float()
        assert max(map(len,touch))==20
        self.inc=arr([row+[E]*(20-len(row)) for row in touch])
        self.dir0=(self.x0[self.d]-self.x0[self.s])/self.rest[:,None]
        inter=np.stack((np.minimum(blockid[s],blockid[d]),np.maximum(blockid[s],blockid[d])),1)
        self.iface=arr(np.unique(inter[blockid[s]!=blockid[d]],axis=0,return_inverse=True)[1].reshape(-1))
        assert len(self.cross)==6930 and len(self.inner)==8200 and int(self.iface.max())==341

    def geometry(self,x):
        dx=x[:,self.d]-x[:,self.s]
        length=dx.norm(dim=-1).clamp_min(1.e-6)
        return (length-self.rest)/self.rest,dx/length[...,None]

    def scatter(self,pair):
        f=pair.new_zeros(len(pair),N,2)
        f.index_add_(1,self.s,pair)
        f.index_add_(1,self.d,-pair)
        return f

    def sum_to_nodes(self,edges):
        f=edges.new_zeros((len(edges),N,*edges.shape[2:]))
        f.index_add_(1,self.s,edges)
        f.index_add_(1,self.d,edges)
        return f

    def interfaces(self,active):
        return active.new_zeros(len(active),342,dtype=torch.int32).index_add_(1,self.iface,active[:,self.cross].int())

    def pieces(self,active):
        # Four Boolean matrix squarings cover paths of length <= 16 in each local block.
        with torch.amp.autocast("cuda",enabled=False):
            g=self.eye.expand(len(active),100,16,16).clone()
            v=active[:,self.inside].float()
            g[:,:,self.ai,self.aj]=v
            g[:,:,self.aj,self.ai]=v
            g=g.reshape(-1,16,16)
            for _ in range(4):
                g=torch.bmm(g,g).clamp_max_(1.)
            roots=g.argmax(-1).view(len(active),100,16)
            labels=self.block.expand(len(active),-1,-1).gather(-1,roots)
            dest=torch.empty((len(active),N),device=self.device,dtype=torch.int64)
            dest[:,self.block]=labels
            return dest
