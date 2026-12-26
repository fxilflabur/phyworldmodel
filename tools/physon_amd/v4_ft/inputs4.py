"""Read-only source pins. Reuse only the original non-test physics, never learned features."""
from pathlib import Path
import os
from gate32 import digest,read,W,S,R,persist

P32=Path(os.environ["P32"])
S32=Path(os.environ["S32"])
PR=Path(os.environ["PR"])
SR=Path(os.environ["SR"])
OLD="2dbba86a7cfa2246466e16cf73cfdcaa71d87753"
PARENT="4a30e78b3ed6fbd6da1e6ca5de1f5f5d6eb662111456e072ec00ecef67727a93"
DATA="d59d9063ee685816d6b5fc4f6cb20753588343c24539f52c8c480afec53fdcc5"
PACK="04ef3b9e024d564e24c20422546747aac85761050badd03f0e371b7d35cfd491"
COUNTS={"fit":512,"dev":64,"cal":64,"release":64}


def pins():
    assert digest(P32/"records/freeze.json")==DATA and digest(PR/"records/seal.json")==PARENT
    for path,p in ((PR,"seal"),(P32,"freeze")):
        lock=read(path/f"records/{p}.json")
        for k,h in lock["programs"].items():
            assert digest(path/k)==h,k
    assert digest(W/"src/launch.py")==read(P32/"records/freeze.json")["programs"]["src/launch.py"]
    p0=Path(os.environ["P0"])/"src/pd_reference_v4.py"
    assert digest(p0)=="9c4fa199e7d29336453d9071aaa3b7bfedfd64d2c5ff434830db28e3699adfec"


def paths(group,i):
    assert group in COUNTS and 0<=i<COUNTS[group] and i%16==0
    return S32/f"data/{group}_{i:04d}.pt"


def source(group,i):
    p=paths(group,i)
    assert p.name in read(R/"sources.json")["raw"]
    return p


def prepare():
    pins()
    prior=read(P32/"records/freeze.json")["train_data"]
    names={}
    for group,n in COUNTS.items():
        for i in range(0,n,16):
            p=paths(group,i)
            assert digest(p)==prior[p.name],p.name
            names[p.name]=prior[p.name]
    assert len(names)==44
    archived=Path("/mnt/sfs_turbo/explorations/archives/physon-amd-p33r-2dbba86/p33r-weights-2dbba86.zip")
    assert digest(archived)==PACK
    models=read(PR/"records/seal.json")["weights"]
    for k,h in models.items():
        assert digest(SR/"models"/k)==h
    persist("sources",dict(baseline=OLD,architecture=PARENT,physics=DATA,raw=names,archive=PACK,
                           n_control_files=len(models),only_physics=True))
    print("PINNED",len(names),len(models),flush=True)


if __name__=="__main__":
    prepare()
