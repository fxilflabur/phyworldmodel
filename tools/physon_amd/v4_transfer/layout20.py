"""All confirmation units, partitions, controls, and primary RNGs."""
from counts20 import SEEDS

ACTIONS=("strike","side","twist","cycle","notch")
A_ARMS=("off","fixed","always","threshold","change","coherent","instant","online")
B_ARMS=("prior","paired","field","oracle")
P_ARMS=("LATCH","prev","prior","fixed","new")
V_ARMS=("direct","initial","joint","native")
PARTS=("A","B","P","V")
METHODS={
 "A":tuple(q+"_"+k for q in ("still","kick") for k in A_ARMS),
 "B":B_ARMS,
 "P":tuple(q+"_"+k for q in ("X","XB") for k in P_ARMS),
 "V":tuple(q+"_"+k for q in ("strike","notch") for k in V_ARMS)}
GROUPS={"A":dict(quiet=256,noise=128,field=128,harsh=256,late=64,double=64,missing=64),
        "B":dict(main=256,wide=256,depth=128,shift=128,joint=128,blank=64),
        "P":dict(main=512,low=64,stress=256)}
GROUPS["V"]=GROUPS["B"]
SHARDS={p:[(g,j) for g,n in group.items() for j in range(n//(64 if p=="P" else 32))]
        for p,group in GROUPS.items()}
RNG=dict(A=2026198018,B=2026198019,P=2026198020,V=2026198021)
BLOCKS=dict(A=3,B=2,P=2)


def span(part,key):
    buckets=GROUPS[part]
    a=0
    for g,n in buckets.items():
        if key==g:
            return a,a+n
        a+=n
    raise KeyError(key)


def assignment(part,x):
    amount=BLOCKS[part]
    lo=x//8*amount
    hi=min(lo+amount,len(SHARDS[part]))
    assert 0<=lo<hi
    return SEEDS[x%8],list(range(lo,hi))


def size(part):
    return ((len(SHARDS[part])+BLOCKS[part]-1)//BLOCKS[part])*8


def matrix(phase):
    jobs=[]
    for i,part in enumerate(("B","A","P")):
        if phase=="new":
            for j,(g,block) in enumerate(SHARDS[part]):
                cost={"A":30,"B":56,"P":68}[part]
                if g in ("wide","joint","depth"):
                    cost+=7
                jobs.append(("new"+part,j,600-i if j==0 else cost))
        else:
            assert phase=="score"
            for j in range(size(part)):
                seed,blocks=assignment(part,j)
                cost={"A":110,"B":220,"P":140}[part]
                w=sum(cost+(40 if SHARDS[part][b][0] in ("wide","joint","depth") else 0) for b in blocks)
                jobs.append(("score"+part,j,950-i if not j else w))
    return sorted(jobs,key=lambda t:-t[2])
