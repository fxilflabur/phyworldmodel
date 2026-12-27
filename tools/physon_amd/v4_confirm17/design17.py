"""Disjoint schedules. Each 3D statistical unit comprises two matched internal states."""
SEEDS=tuple(range(101,109))
SIZES=(512,64,128)
DATA2=2026188200
IDS=(3710000,3720000,3730000)
SPLITS=("main","low","stress")
LIMITS={15:(0,256,320,448),16:(0,256,320,448),17:(0,512,576,704)}
RNG={s:2026188500+s for s in LIMITS}
UNITS=("off","raw","always","rms","trust","known","aug_off","aug_trust")
ARMS={15:tuple(c+"_"+k for c in ("quiet","flex") for k in UNITS),
      16:("prior","field","paired","aug"),
      17:tuple(c+"_"+k for c in ("X","XB") for k in ("HR","LATCH","coarse","kv"))}
SOURCES={s:tuple(("miss" if s==16 and g=="low" else g,i) for g,n in zip(SPLITS,(256,64,128) if s==16 else SIZES)
                    for i in range(0,n,32 if s==16 else 64)) for s in (16,17)}
NJOB={16:32,17:32}


def assignment(stage,index):
    assert 0<=index<NJOB[stage]
    k=index//8
    bounds=((0,4),(4,8),(8,11),(11,14)) if stage==16 else ((0,3),(3,6),(6,9),(9,11))
    return SEEDS[index%8],tuple(range(*bounds[k]))


def jobs(phase):
    items=[]
    for num,s in enumerate((16,17)):
        if phase=="new":
            items.extend((f"new{s}",j,450-num if not j else {16:5,17:6}[s]) for j in range(len(SOURCES[s])))
        else:
            assert phase=="score"
            for j in range(NJOB[s]):
                rate={16:13,17:25}[s]*len(assignment(s,j)[1])
                items.append((f"score{s}",j,450-num if not j else rate))
    return sorted(items,key=lambda q:-q[2])
