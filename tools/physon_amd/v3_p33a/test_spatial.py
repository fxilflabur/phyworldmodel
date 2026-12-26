"""Check masks, per-neighbor identities, gradients and permutation on a real-size synthetic mesh."""
from pathlib import Path
import sys
sys.path[1:1]=[str(Path(__file__).resolve().parents[1]/("v3_"+k)) for k in ("p32","p31","p2","p1","p0")]
import unittest
import torch
from heads32 import EdgeRefiner
from spatial import TYPES,Spatial,attach


def probes(m,device="cpu",amp=False):
    attach(m)
    dev=m.device
    torch.manual_seed(111)
    nominal=sum(p.numel() for p in EdgeRefiner().parameters())
    read=int(m.near_valid.sum(1).argmax())
    assert m.near_valid[read].sum()==38
    adj=m.near_bonds[read]
    assert len(torch.unique(adj))==38 and not (adj==read).any()
    other=m.near_nodes[read]
    v=torch.tensor([[read]],device=dev)
    z=torch.randn(1,1600,32,device=dev)
    args=[torch.randn(1,15130,n,device=dev) for n in (12,8,4,2)]
    base,dyn,extra,raw=args
    mask=torch.zeros((1,m.e),dtype=torch.bool,device=dev)
    mask[:,read]=True
    notes={}
    for kind in TYPES:
        model=Spatial(kind).to(dev)
        n=sum(p.numel() for p in model.parameters())
        assert abs(n/nominal-1)<.05
        partial=mask.clone()
        with torch.no_grad(),torch.amp.autocast("cuda",enabled=amp,dtype=torch.bfloat16):
            projected=model.project(m,z,*args)
            _,fine,coarse=model.messages(m,projected,partial,v)
            assert (fine==0).all() and (coarse is None or (coarse==0).all())
            no_message=model(m,z,*args,partial,v)
            partial[:,adj[0]]=True
            _,f,c=model.messages(m,projected,partial,v)
            assert torch.allclose(f[0,0],projected[2][0,adj[0]].float())
            if c is not None:
                assert torch.allclose(c[0,0],projected[4][0,other[0]].float())
            one=model(m,z,*args,partial,v)
            # Large changes to all disconnected features must have zero effect.
            z2=z.clone()
            z2[:,torch.arange(m.n,device=dev)!=other[0]]+=15
            base2=base.clone()
            base2[~partial]-=13
            banned=model(m,z2,base2,dyn,extra,raw,partial,v)
            assert torch.equal(one,banned)
            base2[:,adj[0]]+=4.
            allowed=model(m,z2,base2,dyn,extra,raw,partial,v)
            sensitivity=float((allowed-one).abs().max())
            assert sensitivity>0
            if model.cross:
                z2[:,other[0]]-=7.
                shift=model(m,z2,*args,partial,v)
                assert not torch.equal(shift,one)
            full=torch.ones_like(partial)
            reference=model(m,z,*args,full,v)
            order=torch.randperm(38,device=dev)
            for name in ("near_bonds","near_valid","near_nodes"):
                t=getattr(m,name)
                t[read]=t[read,order].clone()
            perm=model(m,z,*args,full,v)
            assert torch.allclose(reference,perm,atol=.005 if amp else 1.e-5,rtol=.005 if amp else 1.e-5)
            order=order.argsort()
            for name in ("near_bonds","near_valid","near_nodes"):
                t=getattr(m,name)
                t[read]=t[read,order].clone()
            back=model(m,z,*args,mask,v)
            assert torch.equal(no_message,back)
        with torch.amp.autocast("cuda",enabled=amp,dtype=torch.bfloat16):
            vals=model(m,z,*args,full,torch.cat((v,adj[:7].view(1,-1)),dim=1))
            loss=vals.square().mean()
        loss.backward()
        assert torch.isfinite(loss) and all(w.grad is not None and torch.isfinite(w.grad).all() for w in model.parameters())
        notes[kind]=dict(params=n,excluded_exact=True,empty_exact=True,permutation=float((reference-perm).abs().max()),
                         singleton=True,live_effect=sensitivity,backward=True)
    return dict(ref=nominal,heads=notes)


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_p32 import local_mesh
        cls.m=attach(local_mesh())

    def test_complete_ring(self):
        m=self.m
        for i in [0,39,1608,7000,15129]:
            x,y=m.s[i],m.d[i]
            expected=(((m.s==x)|(m.s==y)|(m.d==x)|(m.d==y))&(torch.arange(m.e)!=i)).nonzero().ravel()
            self.assertTrue(torch.equal(m.near_bonds[i,m.near_valid[i]].sort().values,expected))

    def test_contract(self):
        print(probes(self.m))


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
