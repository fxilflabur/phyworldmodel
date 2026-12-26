"""Read-only parent recipes and dataset seals. No historical evaluation data enter fitting."""
from pathlib import Path
import os
from gate32 import digest,read,W,S,R,persist
from datax import parent,S32,join,FIELDS,PARENT_SHA
from sourcesb import inherited

Q=Path(os.environ["Q"])
P2=Path(os.environ["P2"])
P31=Path(os.environ["P31"])
PY=Path(os.environ["PY_STAGE"])
PB=Path(os.environ["PB"])
FRESH=tuple(range(101,117))
PINS={
    "v3_p2/coarse.py":"a46a0de16f6eeb2d943aa0fcb4c93cb60f5999c5aa6d41c5620959719442812d",
    "v3_p2/training.py":"75861d305ced44a1ab19d28060137bfa756aed62642047bb7b9f74175061e48f",
    "v3_p31/fit31.py":"56faa51223b4761bc5649afa2abbae0e68b9fde1c552fc2b68eebe4790436811",
    "v3_p31/model31.py":"1bac55f19cbbf3ce80fb14f4bfaabcc9bb2c287baec72fc3fee8efef1d25fa37"
}
RECIPE="2a33e628ef45f933c1ae0569ea2d0397fc7d0036a06f659325587fad68fdf5b8"
COARSE="e06e1963a9bed1e15b6d0c42a7b2161c224c945b163088828361209f9c14bcfd"
YHASH="61260c49d0be9685f654c7401f0a87bd4dad00781ce1a5e8792791e39b79116b"
BHASH="a4029e47ee6a8c8b201186fadc1e80f5bf1723d497771ccab19e60d632faf289"


def check_programs():
    parent()
    inherited()
    for base,file,h in ((PY,"frozen",YHASH),(PB,"seal",BHASH)):
        seal=base/f"records/{file}.json"
        assert digest(seal)==h
        for key,value in read(seal)["programs"].items():
            assert digest(base/key)==value
    for k,h in PINS.items():
        f=(P2 if k.startswith("v3_p2/") else P31)/"src"/Path(k).name
        assert digest(f)==h
    assert digest(P31/"protocol/recipe.json")==RECIPE
    cfg=read(P31/"protocol/recipe.json")["arms"]["D"]
    assert cfg["graph"] and cfg["micro"]==608
    return cfg


def prepare():
    check_programs()
    assert digest(Q/"data/coarse.pt")==COARSE
    files=parent()["train_data"]
    selected={k:v for k,v in files.items() if k.startswith(("dev_","cache_dev_","cache_fit_","cal_","release_"))}
    assert len(selected)==48
    for name,h in selected.items():
        assert digest(S32/("work" if name.startswith("cache_") else "data")/name)==h
    persist("sources",dict(pins=PINS,recipe=RECIPE,coarse=COARSE,hashes=[PARENT_SHA,YHASH,BHASH],files=selected,seeds=FRESH))
    print("PINNED",len(selected),len(FRESH))


def source(group):
    assert group in ("cal","release","dev")
    index=read(R/"sources.json")["files"]
    files=[S32/f"data/{group}_{i:04d}.pt" for i in range(0,64,16)]
    for f in files:
        assert digest(f)==index[f.name]
    return join(files,FIELDS+(("internal",) if group=="release" else ()))


if __name__=="__main__":
    prepare()
