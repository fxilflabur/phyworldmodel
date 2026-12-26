"""Separate post-score performance study. Pinned development inputs and FP32 only."""
import copy
import statistics
import numpy as np
import torch
import core32 as C
from gate32 import read,W,R,S,digest
from controls4 import FW,WS
from paired4 import load_net
from world4 import forecast,strict,initial_history
from physics4 import prepare_mesh,inputs,material_sequence,initial_peak,static_inputs,current,plan
from load4 import timed,data,exact
from legacy4 import restore_old,predict_old
import fused4 as fast


def settings(seed,at):
    return read(FW/f"records/refit-eval/devSTE_{seed}.json")["result"]["controls"][str(at)]


def qkv_args(m,net,view,at):
    obs,drive=view
    c=plan(m,drive)
    time=net.encode_frame(initial_history(m,c,obs,at//4),torch.zeros(len(obs["x"]),16,device=m.device,dtype=torch.bool))
    material=net.encode_prefix(material_sequence(m,obs,at))
    initial,vel=static_inputs(m,c,obs,at)
    live=(obs["first"]>at).contiguous()
    high=initial_peak(m,obs,vel)
    pos=obs["x"][:,-1]
    st,u=m.geometry(pos)
    node,edge=current(m,c,pos,vel,at,st,u,live,high)
    z=net.cells(m,time+net.now(node),m.pieces(live))
    p=net.particles
    pt=p.qkv(p.norm(z))
    bias=p.edge_bias(edge)
    v=p(m,z,edge,live)
    b=net.bonds
    h=b.node_norm(v)
    ctx=b.context(h)
    tok=b.embed(torch.cat((initial,edge,material),-1))
    cond=tok+.5*(ctx[:,m.s]+ctx[:,m.d])
    seq=b.qkv(b.norm(cond))
    return pt,bias,live,tok,ctx,seq,b.kv(h)


def regular_scores(m,x,bias,active):
    q,k,v=x.view(len(x),m.n,3,4,8).unbind(2)
    mask=active[:,m.safe_inc]&m.slot_ok
    scores=(q[:,:,None]*k[:,m.neighbors4]).sum(-1)*(8**-.5)
    scores=(scores+bias[:,m.safe_inc]).masked_fill(~mask[...,None],-1.e12)
    return torch.cat((scores,((q*k).sum(-1)*(8**-.5))[:,:,None]),2)


def regular_neighbors(m,x,a):
    v=x.view(len(x),m.n,3,4,8)[:,:,2]
    return ((a[:,:,:-1,:,None]*v[:,m.neighbors4]).sum(2)+a[:,:,-1,:,None]*v).flatten(2)


def regular_bond(m,z,kv):
    q,kc,vc=z.view(len(z),m.e,3,4,8).unbind(2)
    k,v=kv.view(len(z),m.n,2,4,8).unbind(2)
    a,b,c=(q*k[:,m.s]).sum(-1),(q*k[:,m.d]).sum(-1),(q*kc).sum(-1)
    hi=torch.maximum(c,torch.maximum(a,b))
    left,right,own=[((p-hi)*(8**-.5)).exp() for p in (a,b,c)]
    denom=left+right+own
    return ((left/denom)[...,None]*v[:,m.s]+(right/denom)[...,None]*v[:,m.d]+(own/denom)[...,None]*vc).flatten(2)


def micro(reference,candidates):
    times={}
    target=reference()
    for tag,fun in [("eager",reference),*candidates]:
        t=C.now()
        value=fun()
        cold=C.now()-t
        equal=torch.equal(value,target)
        diff=float((value-target).abs().max())
        num=int((value!=target).sum())
        for _ in range(3):
            fun()
        logs=[]
        for i in range(16):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            fun()
            b.record()
            logs.append((a,b))
        torch.cuda.synchronize()
        ms=[a.elapsed_time(b) for a,b in logs]
        times[tag]=dict(cold_s=cold,median_ms=statistics.median(ms),samples=ms,exact=equal,max_delta=diff,changed=num)
        print(tag,round(times[tag]["median_ms"],4),equal,diff,num,flush=True)
    approved=[k for k,z in times.items() if z["exact"] and z["median_ms"]<times["eager"]["median_ms"]*.98]
    pick=min(approved,key=lambda k:times[k]["median_ms"]) if approved else "eager"
    return dict(variants=times,selected=pick)


def test_kernels(m,net,d):
    views=inputs(d,128)
    p,bias,live,tok,ctx,z,kv=qkv_args(m,net,views,128)
    print("B64",tuple(z.shape),[a.is_contiguous() for a in (p,bias,live,tok,ctx,z,kv,m.s,m.d,m.neighbors4)],flush=True)
    assert m.s.is_contiguous() and m.d.is_contiguous()
    results={}
    results["context"]=micro(lambda:tok+.5*(ctx[:,m.s]+ctx[:,m.d]),[("fused",lambda:fast.context(m,tok,ctx))])
    results["bond"]=micro(lambda:regular_bond(m,z,kv),[(f"{int(tree)}{int(lib)}_{block}",
                             lambda t=tree,l=lib,u=block:fast.bond(m,z,kv,t,l,u))
                             for tree,lib,block in [(True,True,32),(False,True,32),(True,False,32),(True,True,64)]])
    results["neighbor_scores"]=micro(lambda:regular_scores(m,p,bias,live),
                                   [("tree",lambda:fast.neighbor_scores(m,p,bias,live,True)),
                                    ("sum",lambda:fast.neighbor_scores(m,p,bias,live,False))])
    alpha=regular_scores(m,p,bias,live).softmax(2)
    results["neighbor_value"]=micro(lambda:regular_neighbors(m,p,alpha),[("fused",lambda:fast.neighbor_value(m,p,alpha))])
    return results


@torch.no_grad()
def probe(name,seed):
    strict()
    m=prepare_mesh(C.Mesh())
    net=load_net(seed)
    d=data("dev")
    if name=="probeOps":
        tested=test_kernels(m,net,d)
        return dict(source="dev",seed=seed,unique=64,results=tested,work_units=64)
    from full_run import test
    return test(name,seed,m,net,d)
