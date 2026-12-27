"""Selection before locking. Only training, development and calibration receipts are admissible."""
from statistics import mean
from pathlib import Path
from gate32 import W,R,S,read,success,digest,persist
from paper import SEEDS,parent
from camera9 import MODES
from state8 import GRID


def select():
    assert not (R/"lock.json").exists()
    parent(True)
    success("fit",24)
    values=[]
    keys={}
    for i,setting in enumerate(GRID):
        q=read(R/f"fit/tune8_{i}.json")["result"]
        assert q["split"]=="cal" and q["index"]==i and list(setting)==q["settings"]
        assert q["criterion"]==mean(z["values"]["objective"] for z in q["rows"])
        values.append(q["criterion"])
    best=min(range(len(values)),key=lambda i:(values[i],i))
    for s in SEEDS:
        x=read(R/f"fit/fit9_{s}.json")["result"]
        z=read(R/f"fit/fit10_{s}.json")["result"]
        assert x["seed"]==z["seed"]==s and set(x["models"])==set(MODES)
        for mode,a in x["models"].items():
            p=S/f"models/cam{mode}_{s}.pt"
            assert a["best"]==min(q["dev"] for q in a["curve"]) and digest(p)==a["hash"]
            keys[p.name]=a["hash"]
        volume=S/f"models/volume_{s}.pt"
        assert z["best"]==min(q["dev"] for q in z["trace"]) and digest(volume)==z["hash"]
        keys[volume.name]=z["hash"]
    assert len(set(keys.values()))==40
    persist("strategy",dict(seeds=SEEDS,models=keys,confidence=dict(values=GRID[best],index=best,cost=values),
                            modalities=MODES,source="fit+dev+cal",selection=digest(Path(__file__))))
    print("FIXED",len(keys),best,GRID[best],values,flush=True)


if __name__=="__main__":
    select()
