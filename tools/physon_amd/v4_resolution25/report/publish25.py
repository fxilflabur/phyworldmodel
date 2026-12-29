"""Export scalar scores and a portable audit of the research package. No model import."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import verify25 as v
import numpy as np


def output(path,obj):
    payload = json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if path.is_file():
        assert path.read_text(encoding="utf8")==payload,("inconsistent export",path)
        return
    with path.open("x",encoding="utf8",newline="\n") as f:
        f.write(payload)


def merge(parent, panel, n, arms):
    blocks = []
    metadata = []
    for i in range(0,n,64):
        key = f"{panel}_{i}"
        path = parent/(key+".npz")
        rec = v.read(path.with_suffix(".json"))
        assert rec["scheme"]==key and rec["sha"]==v.sha(path)
        assert rec["families"]==64 and rec["start"]==i and rec["seeds"]==v.SEEDS
        assert rec["residual"]<=2.e-5 and rec["faults"]==0 and set(rec["arms"])==set(arms)
        metadata.append(rec)
        with np.load(path,allow_pickle=False) as f:
            blocks.append({k:f[k].reshape(len(v.SEEDS),64,2) for k in f.files})
    assert all(set(b)==set(blocks[0]) for b in blocks)
    values = {k:np.concatenate([b[k] for b in blocks],axis=1) for k in blocks[0]}
    return values,metadata


def export(root,panel,arms,samples,folder):
    path = folder/"scores"/(panel+".csv.gz")
    path.parent.mkdir(parents=True,exist_ok=True)
    data,receipts = merge(root,panel,samples,arms)
    if not path.exists():
        v.write_table(path,arms,v.SEEDS,data)
    s = v.sha(path)
    copied = v.read_table(path,samples,s)
    assert set(copied)==set(data)
    for k in data:
        np.testing.assert_allclose(data[k],copied[k],rtol=1.e-10,atol=1.e-15)
    return dict(families=samples,batches=receipts,sha=s)


def main(args):
    meta = v.source_test()
    manifest = {}
    folder = args.output
    (folder/"summary").mkdir(parents=True,exist_ok=True)
    for panel in v.PANELS:
        if args.panel and panel!=args.panel:
            continue
        n = meta["panels"][panel.split("_")[0]][panel.split("_")[1]]
        entry = export(args.raw/"private/sealed",panel,v.ARMS,n,folder)
        manifest[panel] = entry
        data = v.read_table(folder/"scores"/(panel+".csv.gz"),n,entry["sha"])
        summary = v.summarize(data,panel)
        output(folder/"summary"/(panel+".json"),summary)
        print(panel,summary["comparison"],flush=True)
    if not args.panel:
        output(folder/"manifest.json",manifest)


if __name__=="__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("raw",type=Path)
    opts.add_argument("--output",type=Path,default=v.ROOT)
    opts.add_argument("--panel",choices=v.PANELS)
    main(opts.parse_args())
