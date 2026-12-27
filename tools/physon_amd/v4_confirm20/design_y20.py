"""Disjoint FT18R–20R follow-up. The first panel remains a separate archive."""
SEEDS=tuple(range(101,109))
ACTIONS=("strike","side","twist","cycle","notch")
METHODS={"A":tuple(mode+"_"+k for mode in ("still","kick") for k in ("off","online","terminal")),
         "B":("prior","original","material","links","joint"),
         "P":tuple(mode+"_"+k for mode in ("X","XB") for k in ("LATCH","prev","first","protected","alternate"))}
GROUPS={"A":dict(late=256,quiet=128,harsh=128,missing=64),
        "B":dict(joint=256,main=128,wide=128,shift=128,blank=64),
        "P":dict(main=1024,low=64,stress=256)}
SHARDS={p:[(g,i) for g,n in groups.items() for i in range(n//(64 if p=="P" else 32))] for p,groups in GROUPS.items()}
RNG=dict(A=2026238518,B=2026238519,P=2026238520)
BATCHES=dict(A=3,B=3,P=3)


def span(part,key):
    n=0
    for g,a in GROUPS[part].items():
        if g==key:
            return n,n+a
        n+=a
    raise ValueError(key)


def assignment(part,i):
    n=BATCHES[part]
    lo=(i//8)*n
    hi=min(lo+n,len(SHARDS[part]))
    assert 0<=lo<hi
    return SEEDS[i%8],list(range(lo,hi))


def size(part):
    n=BATCHES[part]
    return 8*((len(SHARDS[part])+n-1)//n)


def matrix(phase):
    out=[]
    for j,p in enumerate(("B","P","A")):
        if phase=="new":
            for i,(g,x) in enumerate(SHARDS[p]):
                cost=dict(B=40,P=68,A=30)[p]
                out.append(("new"+p,i,600-j if i==0 else cost+(6 if g=="joint" else 0)))
        else:
            assert phase=="score"
            for i in range(size(p)):
                _,b=assignment(p,i)
                cost=sum(dict(B=152,P=112,A=65)[p]+(58 if SHARDS[p][t][0]=="joint" else 0) for t in b)
                out.append(("score"+p,i,970-j if i==0 else cost))
    return sorted(out,key=lambda x:-x[2])
