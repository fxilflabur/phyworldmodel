"""Cross-check public timing, restart and adaptation receipts without loading weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import verify25 as v
sys.path.insert(0,str(Path(__file__).resolve().parent))
from account25 import summarize


def validate(root):
    meta = v.read(root/"lock.json")
    multi = v.read(root/"multi/lock.json")
    traces = v.read(root/"training.json")
    assert len(traces)==16
    for name,row in traces.items():
        arm,number = name.split("_")
        assert int(number)==row["seed"]
        wanted = meta["weights"][number] if arm=="D" else multi["weights"][number][arm]
        assert row["sha"]==wanted
        assert len(row["curve"])==(32 if arm=="D" else 12)
        best = min(row["curve"],key=lambda q:q["dev"])
        assert best["epoch"]==row["selected"] and best["dev"]==row["best"]
    cost = v.read(root/"compute.json")
    v.close(cost["groups"],summarize(cost["jobs"]))
    assert sum(job["status"]==77 for job in cost["jobs"].values())==1
    assert cost["groups"]["primary"]["paired_examples"]==19456
    replay = v.read(root/"replay.json")
    assert replay["bridge"]["primary"]==multi["parents"][0]
    assert replay["bridge"]["model"]==multi["weights"]["101"]["set"]
    assert replay["bridge"]["source"]==multi["sources"]["bridge25.py"]
    assert len(replay["bridge"]["records"])==3
    for q in replay["bridge"]["records"]:
        assert not q["new_input_changes"] and not q["checkpoint_failures"] and q["hard_change"]==0
        assert max(q["ledger"][k] for k in v.CONSERVED)<2.e-6
        assert q["residual"]<2.e-5 and q["nonuniform"]>0
    assert sum(q["examples"]*q["permutations"] for q in replay["bridge"]["records"])==216
    for kind in ("trio","quad","long"):
        row = replay["multi_demo"][kind]
        hd = row["restart"]
        assert hd["equal"]==24 and hd["tamper_rejected"] and hd["per_specimen"]==hd["points"]*9*2*3*4
        cpu = replay["cpu"]["multi"][kind]
        assert cpu["order_equal"]==cpu["fields"]==33 and cpu["mismatched_history_rejected"]
    print("Verified 16 training curves, 216 checkpoint reindexings, 3 material sidecars and lease totals.")
