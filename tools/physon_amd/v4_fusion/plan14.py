"""Pinned disjoint sources, forecast arms and independent scenario group boundaries."""
SIZES=(256,64,128)
GROUPS=("main","low","stress")
STARTS=(3400000,3410000,3420000)
CONFIG=2026148010
SEEDS=tuple(range(101,109))
SHEET=tuple((g,i) for g,n in zip(GROUPS,SIZES) for i in range(0,n,64))
SOLID=tuple(("miss" if g=="low" else g,i) for g,i in SHEET)
BANK=tuple(("miss" if g=="low" else g,i) for g,n in zip(GROUPS,SIZES) for i in range(0,n,16))
SOURCES={11:SHEET,13:SOLID,14:BANK}
ARMS={11:tuple(c+"_"+k for c in ("X","XB") for k in ("HR","LATCH","rule","current","dense","selective")),
      12:tuple(c+"_"+k for c in ("V","VD") for k in ("clear","restored","jpeg","gauss","net","gate")),
      13:("open","log","early","single","second","third","rgb","fixed","memoryless","multi","ideal"),
      14:("prior","explicit","learned","oracle","biased","joint","joint_explicit","joint_oracle","at44","at68")}
EXP={11:128,12:128,13:160,14:160}
RANDOM={11:2026149111,12:2026149112,13:2026149113,14:2026149114}


def assignment(stage,index):
    parts=4 if stage==14 else 2
    assert 0<=index<8*parts
    part=index//8
    blocks=tuple(range(part*7,(part+1)*7)) if stage==14 else ((0,1,2,3) if part==0 else (4,5,6))
    return SEEDS[index%8],blocks


def schedule_jobs():
    jobs=[]
    first=[13,14,11,12]
    for stage in first:
        for k in range(32 if stage==14 else 16):
            t={11:23,12:20,13:9,14:5}[stage]
            length=350-first.index(stage) if k==0 else t*len(assignment(stage,k)[1])
            jobs.append((stage,k,length))
    return sorted(jobs,key=lambda x:-x[-1])
