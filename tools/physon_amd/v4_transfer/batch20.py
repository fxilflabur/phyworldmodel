"""Elastic queue with immutable job identities. Start longer jobs first and use free slots."""
import sys
import pool14
from counts20 import DEV,TRAIN,SEEDS


def jobs(phase):
    if phase.startswith("cache"):
        parts=phase[5:].upper()
        items=[]
        for p in parts:
            for j in range(1,DEV[p]+TRAIN[p]):
                weight={"A":26,"B":10,"P":74,"V":41,"E":27}[p]
                items.append(("data"+p,j,weight+(j%4 if p in ("V","B") else 0)))
        return sorted(items,key=lambda q:-q[2])
    if phase.startswith("fit"):
        parts=phase[3:].upper()
        durations=dict(A=22,B=64,P=27,V=33,E=14)
        return sorted([("fit"+p,seed,durations[p]) for p in parts for seed in SEEDS],key=lambda q:-q[2])
    if phase in ("new","score"):
        from layout20 import matrix
        return matrix(phase)
    raise ValueError(phase)


if __name__=="__main__":
    pool14.matrix=jobs
    pool14.run(sys.argv[1])
