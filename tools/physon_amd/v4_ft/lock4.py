"""Fail-closed source, preparation and pilot ledgers."""
from gate32 import W,S,R,read,digest,persist,success
from inputs4 import pins,COUNTS
import sys


def packed():
    pins()
    files={}
    for phase,n in (("pack-one",1),("pack-pipe",1),("pack",7)):
        q=success(phase,n)
        for j in q["jobs"]:
            r=read(R/phase/(j["name"]+".json"))["result"]
            assert len(r["files"])==4 and r["work_units"]==512
            for z in r["files"]:
                f=S/"work"/z["file"]
                assert f.name not in files and z["size"]==f.stat().st_size and digest(f)==z["sha"]
                files[f.name]=z["sha"]
    assert set(files)=={f"obs_{g}_{i:04d}.pt" for g in ("fit","dev") for i in range(0,COUNTS[g],16)}
    persist("packed",dict(sources=digest(R/"sources.json"),files=files,n_fit=4096,n_dev=512))
    print("PACKED",len(files),flush=True)


if __name__=="__main__":
    assert __debug__
    {"packed":packed}[sys.argv[1]]()
