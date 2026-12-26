"""Read-only P1 evidence cross-check. Execute with the project Python, cwd=P1 run, PYTHONPATH=src.
Outputs aggregates and content hashes only. Does not generate predictions or touch archived runs.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from aggregate_p1 import paired_event_bootstrap
import build_p1_datasets as build

ROOT = Path("/mnt/sfs_turbo/explorations/projects/world-model")
R = ROOT / "amd_v03_p1"
def digest(f):
    with f.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(file.read()).hexdigest()

def main():
    summary = json.loads(Path("records/p1_summary.json").read_text())
    queue = json.loads(Path("records/p1_queue.json").read_text())
    created = queue["created_at"]
    ev = torch.load(R / "processed/p1_events.pt", map_location="cpu", weights_only=True)
    true = ev["state_tok"][870:,16:,:2].argmax(-1).numpy()
    repeat = np.repeat(ev["state_tok"][870:,15:16,:2].argmax(-1).numpy(),48,axis=1)
    base = dict(pred_cls=repeat, true_cls=true, pred_rate=np.zeros_like(true), true_rate=np.zeros_like(true),
                pred_xy=np.zeros((*true.shape,2)), true_xy=np.zeros((*true.shape,2)))
    seen = set()
    num_old = 0
    keys = np.array([100*i+t for i in range(870,1024) for t in build.EVAL_TIMES])
    assert len(keys) == 1232
    result = {}
    for job in queue["jobs"]:
        arm, seed, jid = job["arm"], job["seed"], job["id"]
        assert job["status"] == "done" and (arm,seed) not in seen
        seen.add((arm,seed))
        assert (job["finished_at"] < created) == (job["track"] == "p1b")
        num_old += int(job["finished_at"] < created)
        pred = R / "preds" / (jid+".npz")
        rec = Path("records/p1_jobs") / (jid+".json")
        with np.load(pred,allow_pickle=False) as z:
            if job["track"] == "p1a":
                assert np.array_equal(z["cluster_keys"],keys)
                assert z["n_bonds"].sum() == 3481234
                assert (z["pos_hist"].sum()+z["neg_hist"].sum()) == 3481234
                assert np.isfinite(z["nll_sum"]).all()
            else:
                assert np.array_equal(z["true_cls"],true)
                assert z["tf_pred_cls"].shape == (154,48)
        result[jid] = [digest(pred),digest(rec)]
    assert len(seen)==55 and num_old==25
    checks = {}
    for arm in ("E2_Clock_HardAR","E3_Clock_BlockNAR"):
        signals = []
        for seed in range(42,47):
            with np.load(R/"preds"/f"{arm}_s{seed}.npz") as z:
                signals.append(dict(base,pred_cls=z["pred_cls"]))
        comp = paired_event_bootstrap(signals,[base])
        checks[arm]={k:comp[k] for k in ("far_acc_diff","far_macro_f1_diff")}
        assert all(v["ci95_lo"]>0 for v in checks[arm].values())
    # Perturb all three measured histories, in each loading regime on held-out scenes.
    modes={}
    for i in range(870,1024):
        file=ROOT/"amd_v03_p0/data_v4"/f"scene_{i:04d}.npz"
        with np.load(file) as z:
            mode=int(z["load_mode"])
            if mode in modes:
                continue
            modes[mode]=i
            data=dict(z)
        src,dst,rest,x0=[data[k] for k in ("src","dst","rest","x0")]
        ls,ld,lr,_=build.local_topology()
        build._init_worker(src,dst,rest,x0,ls,ld,lr,*build.build_block_maps(src,dst,ls,ld))
        for t in build.EVAL_TIMES:
            altered={k:v.copy() for k,v in data.items()}
            for k in ("positions","damage"):
                altered[k][t+1:]=np.nan
            altered["broken"][t+1:]=~altered["broken"][t+1:]
            a=build._extract_patches_from_scene(data,(t,),i,False)
            b=build._extract_patches_from_scene(altered,(t,),i,False)
            for j in [0,1]:
                assert np.isfinite(b[j]).all() and np.array_equal(a[j],b[j])
        if len(modes)==4:
            break
    assert len(modes)==4
    src_files = sorted(Path("src").glob("*.py"))
    results = sorted([*Path("records").glob("p1_*.json"),*Path("tables").glob("p1*.csv"),
                      *Path("state").glob("p1-w*/lock.json"),*Path("state").glob("p1-w*/release.json")])
    assert len(results)==25 and len(src_files)==6
    assert summary["datasets_meta"]==json.loads((R/"processed/p1_datasets_meta.json").read_text())
    out=dict(run=summary["run"],checked_jobs=len(seen),p1a_rebuilt=len(seen)-num_old,p1b_reused=num_old,
             far_persistence_acc=float((repeat[:,32:]==true[:,32:]).mean()),vs_persistence=checks,
             n_boot=10000,seed=2026,test_scenes=154,tf_positions=int(true.size),
             corruption_cases=len(modes)*len(build.EVAL_TIMES),sample_scene_by_mode=modes,
             src_and_results={str(f):digest(f) for f in src_files+results},
             preds_records_digest=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest(),
             processed={f.name:digest(f) for f in sorted((R/"processed").iterdir()) if f.is_file()})
    print(json.dumps(out,sort_keys=True,indent=2))

if __name__=="__main__":
    main()
