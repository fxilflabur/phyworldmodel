"""Exact pair matrix and seed/batch partitions for the v0.4 confirmation."""
from transformer4 import CUTS
import numpy as np

SEEDS=tuple(range(101,117))
SUBSET=SEEDS[:8]
PARTITIONS=((0,1),(2,3),(4,5),(6,7),(8,9,10))
BATCH=64
GROUPS={"nominal":(0,512),"low":(512,576),"stress":(576,704)}
GENERATORS=(2026124001,2026124002,2026124003)
FIRST=(2100000,2110000,2120000)
SIZES=(512,64,128)
SIGMAS=(.25,.25,.35)
OLD=("record19","A019","risk19","A032","hybrid32")
NEW=("ft_record19","ft19","ft_record32","ft32","base19","base32")
COMMON=("one19","one32","base_one19","base_one32")
RETRAIN=("now19","now32","self19","self32")
DROP={"node_drop19":"no_node_time","bond_drop19":"no_bond_time","region_drop19":"no_region",
      "neighbor_drop19":"no_neighbors"}
SENSORY="damage_frozen32"
COMPLETE=OLD+NEW+COMMON
AUX=RETRAIN+tuple(DROP)+(SENSORY,)
MAIN=(("ft19","risk19"),("ft32","hybrid32"))
RECORD=(("ft19","ft_record19"),("ft32","ft_record32"))
COMPARISONS=MAIN+RECORD+(("ft19","A019"),("ft32","A032"),("ft19","base19"),("ft32","base32"),
                         ("one19","base_one19"),("one32","base_one32"),("A019","record19"),
                         ("risk19","A019"),("hybrid32","A032"),("base19","risk19"),("base32","hybrid32"),
                         ("ft19","one19"),("ft32","one32"))
EXPLAIN=(("ft19","now19"),("ft32","now32"),("ft19","self19"),("ft32","self32"),
         *(("ft19",k) for k in DROP),("ft32",SENSORY))


def partition(job):
    assert 0<=job<80
    seed=SEEDS[job%16]
    return seed,PARTITIONS[job//16]


def variants(seed,batch):
    return COMPLETE+(AUX if seed in SUBSET and batch<8 else ())


def moment(key):
    assert key.endswith(("19","32"))
    return 76 if key.endswith("19") else 128


def group(job):
    assert 0<=job<11
    return 0 if job<8 else (1 if job==8 else 2)


def selector(tag):
    if tag in OLD:
        return "legacy"
    if tag.startswith("base"):
        return "base"
    if tag in RETRAIN:
        return tag[:-2]
    return "full"


def common_variant(tag):
    return tag in COMMON


def reuse_key(k):
    # A common threshold trajectory is identical to the calibrated version only when limit=1.
    assert k in COMMON
    return ("base" if k.startswith("base") else "ft")+k[-2:]
