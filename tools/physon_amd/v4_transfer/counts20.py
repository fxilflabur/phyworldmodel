"""Non-test shard counts. Each shard contains 32 matched families or 64 distinct sheets."""
DEV={"A":4,"B":8,"P":2,"V":4,"E":4}
TRAIN={"A":80,"B":128,"P":24,"V":48,"E":80}
PARTS=tuple(DEV)
SEEDS=tuple(range(101,109))


def offset(part,index):
    if not 0<=index<DEV[part]+TRAIN[part]:
        raise ValueError((part,index))
    train=index>=DEV[part]
    j=index-DEV[part] if train else index
    group=("fit" if train else "dev") if part not in ("V","E") else ("volume" if train else "vdev")
    # Rotate the nominal parent independently of update labels and geometry.
    return group,j,101+((j//4+3*(j%4))%8)
