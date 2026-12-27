"""Independent, CPU-only re-evaluation of revised support and pixel compression."""
from pathlib import Path
from statistics import mean
import sys
import numpy as np
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
R=ROOT/"results/amd_v04_revision"
sys.path.insert(0,str(SRC.parent/"v4_wave"))
from verify_wave import (read,result,table,sha,check_queue,check_files,pinned,panel,
                         score_jobs,read_cells,equal_rows,direct_interval,same)
from statistics8r import CONFIDENCE,CAMERA,paired,verdict,GROUPS


def check_calibration(lock):
    assert lock["parent"]==sha(R.parent/"amd_v04_wave/lock.json")
    assert lock["weights"]==read(R.parent/"amd_v04_wave/lock.json")["weights"]
    assert lock["quality"]==65 and lock["reps"]==50000 and lock["rng"]==2026128250
    assert lock["media"]==list(CAMERA) and lock["paths"]==list(CONFIDENCE)
    assert check_queue(R,"pilot",1)["finished"]<check_queue(R,"tune",9)["registered"]
    assert result(R,"pilot","pilotR_101")["guard"]
    check=check_queue(R,"check",2)
    sel=read(R/"selected.json")
    assert check_queue(R,"tune",9)["finished"]<sel["at"]<check["registered"]<check["finished"]<lock["at"]
    assert lock["selected"]==sha(R/"selected.json")
    for s in (101,102):
        x=result(R,"check",f"testR_{s}")
        assert x["status"]=="PASS" and x["latch"] and x["depth_equal"] and x["jpeg_bytes"]>0
    grid=[(b,k) for k in (.12,.24) for b in (.5,1.,2.,3.)]
    assert [list(v) for v in grid]==sel["grid"]
    for j in range(9):
        rec=result(R,"tune",f"tuneR_{j}")
        assert rec["index"]==j and rec["source"]=="cal" and len(rec["rows"])==4
        for key in ("X","XB"):
            for col,value in sel["groups"][j][key].items():
                same(mean(q["metrics"][col] for q in rec["rows"] if q["mode"]==key),value)
    for j in range(8):
        penalty=0
        values=[]
        for channel in ("X","XB"):
            a=sel["groups"][j][channel]
            b=sel["groups"][8][channel]
            penalty+=sum((a["energy"]>=b["energy"],a["early"]>.8*b["early"],a["support"]>=b["support"],
                          a["end"]>1.02*b["end"],a["velocity"]>1.02*b["velocity"],a["f1"]<b["f1"]-.01))
            values.append(sum(w*a[k]/b[k] for k,w in zip(("end","velocity","energy","support","drag48"),
                                                       (.30,.15,.20,.15,.20))))
        np.testing.assert_allclose(sel["criteria"][j],[penalty,mean(values),j])
    assert sel["choice"]==min(sel["criteria"])[2]
    assert sel["grid"][sel["choice"]]==sel["settings"]==lock["policy"]


def camera():
    codes=table(R,"codec")
    assert len(codes)==56
    for b in range(7):
        g=[r for r in codes if int(r["batch"])==b]
        assert len(g)==8 and len({(z["sha"],z["size"]) for z in g})==1 and all(float(r["codec"])>0 for r in g)
    for row in table(R,"vision"):
        a,b=GROUPS[row["group"]]
        x=np.loadtxt(R/f'tables/pixels_{row["path"]}.csv',delimiter=",",skiprows=1).reshape(448,8,4,-1)[a:b]
        assert (x[...,0]==np.arange(a,b)[:,None,None]).all() and (x[...,1]==np.arange(101,109)[None,:,None]).all()
        assert (x[...,2]==np.array([36,40,44,48])[None,None,:]).all()
        accepted,valid,tp,bad,total,sq,before=x[...,3:].sum((0,1,2))
        n=(b-a)*8*4
        assert tp+bad==accepted and accepted<=n*1600
        for name,v in dict(coverage=accepted/(n*1600),false=bad/n,local_mae=total/tp,precision=tp/accepted,
                            recall=tp/valid,rmse=np.sqrt(sq/tp),before=before/tp).items():
            same(row[name],v)


def main(hashes=True):
    assert __debug__
    count=check_files(R,SRC) if hashes else 0
    lock=pinned("lock.json",R,SRC)
    check_calibration(lock)
    jobs=panel(R,lock,True)
    summary=score_jobs(R,jobs,True)
    assert summary["program"]==sha(SRC/"report8r.py")
    streams,names,measured=read_cells(R,{"FT8":CONFIDENCE,"FT9":CAMERA})
    comparisons=paired(streams,names,"main")+paired(streams,names,"stress")
    equal_rows(table(R,"paired"),comparisons)
    rows=verdict(measured,comparisons)
    equal_rows(table(R,"gates"),rows)
    deltas=[]
    for v in rows:
        stage="FT8" if v["col"]=="kin_abs" else "FT9"
        q=streams[stage]
        k=names[stage].index(v["col"])
        deltas.append(q[v["left"]][:256,:,k]-q[v["right"]][:256,:,k])
    direct_interval(np.stack(deltas,-1),2026128250,rows)
    assert summary["energy"]==all(r["passed"] for r in rows[:2])
    assert summary["repair"]==all(r["correction"] for r in rows[:2])
    assert summary["compressed"]==all(r["passed"] for r in rows[2:])
    camera()
    print("PASS FT8R / FT9R",count,"files",summary["trajectories"],"rollouts",summary["energy"],summary["repair"],summary["compressed"])


if __name__=="__main__":
    main()
