"""FP32-only selected fusion candidates. Training and the accepted FT3 paths remain untouched."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from transformer4 import DIMS,HEADS,W,BondDecoder,ParticleAttention


@triton.jit
def _sum8(x,B:tl.constexpr,TREE:tl.constexpr):
    if TREE:
        a=tl.sum(tl.reshape(x,(B,2,4)),1)
        b=tl.sum(tl.reshape(a,(B,2,2)),1)
        return tl.sum(b,1)
    else:
        return tl.sum(x,1)


@triton.jit
def _bond(QKV,KV,src,dst,OUT,TOTAL,E:tl.constexpr,N:tl.constexpr,
          B:tl.constexpr,TREE:tl.constexpr,LIB:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B)
    used=j<TOTAL
    row=j//4
    eid=row%E
    sample=row//E
    p=tl.load(src+eid,used,0).to(tl.int32)+sample*N
    r=tl.load(dst+eid,used,0).to(tl.int32)+sample*N
    offset=(j%4)[:,None]*8+tl.arange(0,8)[None,:]
    my=row[:,None]*96+offset
    pi=p[:,None]*64+offset
    ri=r[:,None]*64+offset
    q=tl.load(QKV+my,used[:,None],0.)
    ka=tl.load(KV+pi,used[:,None],0.)
    kb=tl.load(KV+ri,used[:,None],0.)
    kc=tl.load(QKV+my+32,used[:,None],0.)
    a=_sum8(q*ka,B,TREE)
    b=_sum8(q*kb,B,TREE)
    c=_sum8(q*kc,B,TREE)
    mx=tl.maximum(c,tl.maximum(a,b))
    if LIB:
        wa=libdevice.exp((a-mx)*0.3535533905932738)
        wb=libdevice.exp((b-mx)*0.3535533905932738)
        wc=libdevice.exp((c-mx)*0.3535533905932738)
    else:
        wa=tl.exp((a-mx)*0.3535533905932738)
        wb=tl.exp((b-mx)*0.3535533905932738)
        wc=tl.exp((c-mx)*0.3535533905932738)
    denom=(wa+wb)+wc
    va=tl.load(KV+pi+32,used[:,None],0.)
    vb=tl.load(KV+ri+32,used[:,None],0.)
    vc=tl.load(QKV+my+64,used[:,None],0.)
    z=tl.div_rn(wa,denom)[:,None]*va+tl.div_rn(wb,denom)[:,None]*vb+tl.div_rn(wc,denom)[:,None]*vc
    tl.store(OUT+row[:,None]*32+offset,z,used[:,None])


@triton.jit
def _context(X,H,src,dst,OUT,TOTAL,E:tl.constexpr,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)*B+tl.arange(0,B)
    used=row<TOTAL
    e=row%E
    p=tl.load(src+e,used,0).to(tl.int32)+(row//E)*N
    r=tl.load(dst+e,used,0).to(tl.int32)+(row//E)*N
    j=tl.arange(0,32)[None,:]
    ix=row[:,None]*32+j
    a=tl.load(H+p[:,None]*32+j,used[:,None],0.)
    b=tl.load(H+r[:,None]*32+j,used[:,None],0.)
    x=tl.load(X+ix,used[:,None],0.)
    tl.store(OUT+ix,x+0.5*(a+b),used[:,None])


@triton.jit
def _neighbor_dot(X,Bias,NB,IDX,Valid,Live,OUT,TOTAL,N:tl.constexpr,E:tl.constexpr,
                  B:tl.constexpr,TREE:tl.constexpr):
    # The lane numbered 20 is the particle itself, with no edge bias.
    j=tl.program_id(0)*B+tl.arange(0,B)
    used=j<TOTAL
    local=j%4
    t=j//4
    row=t//21
    slot=t%21
    node=row%N
    sid=node*20+slot
    not_self=slot!=20
    other=tl.load(NB+sid,used&not_self,0).to(tl.int32)
    other=tl.where(not_self,(row//N)*N+other,row)
    bond=tl.load(IDX+sid,used&not_self,0).to(tl.int32)+(row//N)*E
    ok=tl.load(Valid+sid,used&not_self,0).to(tl.int1)
    on=tl.load(Live+bond,used&not_self,0).to(tl.int1)
    allowed=tl.where(not_self,ok&on,True)
    shift=local[:,None]*8+tl.arange(0,8)[None,:]
    q=tl.load(X+row[:,None]*96+shift,used[:,None],0.)
    k=tl.load(X+other[:,None]*96+32+shift,used[:,None],0.)
    dot=_sum8(q*k,B,TREE)*0.3535533905932738
    bias=tl.load(Bias+bond*4+local,used&not_self,0.)
    tl.store(OUT+j,tl.where(allowed,dot+bias,-1.e12),used)


@triton.jit
def _neighbor_value(X,A,NB,OUT,TOTAL,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)*B+tl.arange(0,B)
    used=row<TOTAL
    shift=tl.arange(0,32)[None,:]
    idx=(row%N)*20
    offset=(row//N)*N
    zero=tl.full((B,32),0.,tl.float32)
    a=zero
    b=zero
    c=zero
    d=zero
    for lane in tl.static_range(20):
        other=tl.load(NB+idx+lane,used,0).to(tl.int32)+offset
        val=tl.load(X+other[:,None]*96+64+shift,used[:,None],0.)
        w=tl.load(A+(row[:,None]*21+lane)*4+shift//8,used[:,None],0.)
        if lane%4==0:
            a=a+val*w
        elif lane%4==1:
            b=b+val*w
        elif lane%4==2:
            c=c+val*w
        else:
            d=d+val*w
    v=tl.load(X+row[:,None]*96+64+shift,used[:,None],0.)
    self_weight=tl.load(A+(row[:,None]*21+20)*4+shift//8,used[:,None],0.)
    tl.store(OUT+row[:,None]*32+shift,((a+b)+c)+d+v*self_weight,used[:,None])


def guard(*vectors):
    assert not torch.is_grad_enabled(), "Inference only"
    assert all(x.is_cuda and x.dtype==torch.float32 and x.is_contiguous() for x in vectors)


def context(m,x,h):
    guard(x,h)
    out=torch.empty_like(x)
    count=m.e*len(x)
    _context[(triton.cdiv(count,16),)](x,h,m.s,m.d,out,count,m.e,m.n,16,num_warps=4,enable_fp_fusion=False)
    return out


def bond(m,x,h,tree=True,lib=True,block=32):
    guard(x,h)
    out=x.new_empty(len(x),m.e,32)
    count=m.e*len(x)*4
    _bond[(triton.cdiv(count,block),)](x,h,m.s,m.d,out,count,m.e,m.n,block,tree,lib,num_warps=4,enable_fp_fusion=False)
    return out


def neighbor_scores(m,x,bias,live,tree=True):
    guard(x,bias)
    assert live.is_contiguous() and m.neighbors4.is_contiguous()
    scores=x.new_empty(len(x),m.n,21,4)
    count=len(x)*m.n*21*4
    _neighbor_dot[(triton.cdiv(count,64),)](x,bias,m.neighbors4,m.safe_inc,m.slot_ok,live,scores,count,m.n,m.e,64,tree,
                                            num_warps=4,enable_fp_fusion=False)
    return scores


def neighbor_value(m,x,a):
    guard(x,a)
    out=x.new_empty(len(x),m.n,32)
    count=len(x)*m.n
    _neighbor_value[(triton.cdiv(count,8),)](x,a,m.neighbors4,out,count,m.n,8,num_warps=4,enable_fp_fusion=False)
    return out
