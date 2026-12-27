"""The official unit is a specimen (FT15/17) or a matched family of two (FT16)."""
import numpy as np
SEEDS=tuple(range(101,109))
SIZES=(256,64,128)
DATA2=2026178200
IDS=(3600000,3610000,3620000)
SPLITS=("main","low","stress")
SECTIONS={"main":(0,256),"control":(256,320),"stress":(320,448)}
ARM15=("body","contact","rigid","blocks","smooth","log","memoryless","point","visible","local")
ARM16=("intact","prior","uniform","template","material","links","paired","single","field","oracle","prior_live","joint")
ARM17=tuple(c+"_"+label for c in ("X","XB") for label in ("HR","LATCH","dense","force","coarse","blind","self","bias","kv","swapped"))
ARMS={15:ARM15,16:ARM16,17:ARM17}
STEPS={15:160,16:160,17:128}
RNG={s:2026178500+s for s in ARMS}
SOURCES={s:tuple(("miss" if s!=17 and g=="low" else g,i) for g,n in zip(SPLITS,SIZES)
                for i in range(0,n,32 if s==16 else 64)) for s in ARMS}


def assignment(stage,index):
    parts=4 if stage==16 else 2
    assert 0<=index<parts*8
    k=index//8
    bounds=((0,4),(4,8),(8,11),(11,14)) if stage==16 else ((0,4),(4,7))
    return SEEDS[index%8],tuple(range(*bounds[k]))


def jobs(phase):
    items=[]
    for num,s in enumerate((15,16,17)):
        if phase=="new":
            items.extend((f"new{s}",j,450-num if not j else {15:3,16:5,17:6}[s]) for j in range(len(SOURCES[s])))
        else:
            assert phase=="score"
            for j in range(32 if s==16 else 16):
                weight={15:9,16:13,17:43}[s]*len(assignment(s,j)[1])
                items.append((f"score{s}",j,450-num if not j else weight))
    return sorted(items,key=lambda q:-q[2])
