"""Run the longest available independent shards first under the existing leases."""
import pool14
import sys
from generate_r20 import DEV,TRAIN


def jobs(phase):
    if phase=="cache":
        return [("data"+part,i,w) for part,w in (("A",23),("B",17)) for i in range(1,DEV[part]+TRAIN[part])]
    if phase=="fit":
        return [("fit"+part,i,w) for part,w in (("A",60),("B",24)) for i in range(101,109)]
    if phase=="ceiling":
        return [("extraP",i,55) for i in range(32)]
    if phase=="paired1":
        return [("matchedP",i,85) for i in range(1,16)]
    if phase=="margin":
        return [("gridP",i,115) for i in range(16)]
    if phase=="finalp":
        return [("compareP",i,65) for i in range(24)]
    if phase=="tuneab":
        return [("tune"+part,i,n) for part,n in (("A",25),("B",15)) for i in range(16)]
    from design_y20 import matrix
    return matrix(phase)


if __name__=="__main__":
    pool14.matrix=jobs
    pool14.run(sys.argv[1])
