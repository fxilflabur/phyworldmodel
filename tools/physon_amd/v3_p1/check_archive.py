"""Offline checks beyond the original P1 verifier. Python 3, no GPU or data files."""
import csv
import json
import statistics
from pathlib import Path

import verify_p1 as legacy

R = legacy.RES_DIR
SRC = Path(__file__).parent


def read(rel):
    return json.loads((R / rel).read_text(encoding="utf8"))


def main():
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    legacy.main()
    a, old, s, q = map(read, ["supplement.json", "p1_summary_central_diff_audit.json", "p1_summary.json", "p1_queue.json"])
    assert len(a["src_and_results"]) == 31 and a["corruption_cases"] == 32
    for name, digest in a["src_and_results"].items():
        local = SRC / Path(name).name if name.startswith("src/") else R / (name if name.startswith("state/") else Path(name).name)
        assert legacy.sha256(local) == digest, name
    assert a["checked_jobs"] == 55 and a["p1b_reused"] == 25 and a["p1a_rebuilt"] == 30
    assert a["n_boot"] == 10000 and a["tf_positions"] == 154 * 48
    assert s["run"] == old["run"] == a["run"]
    for w in s["efficiency"]["workers"]:
        name = w["worker"]
        lk, rl = (read(f"state/{name}/{f}.json") for f in ("lock", "release"))
        assert lk["gpu"] == rl["gpu"] == w["gpu"] and w["seconds"] == rl["seconds"]
        assert lk["at"] < rl["at"] and w["code"] == rl["code"] == 0
        assert all(not lk[p]["process"] and not lk[p]["reserved"] for p in ("before", "after"))
    done = set()
    for j in q["jobs"]:
        done.add((j["arm"], j["seed"]))
        assert (j["finished_at"] < q["created_at"]) == (j["track"] == "p1b")
    assert len(done) == 55
    for t, cols in (("p1a", ("test_pr_auc", "test_f1")), ("p1b", ("far_acc", "far_f1"))):
        with (R / f"{t}_per_seed.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for arm, record in s[t + "_arms"].items():
            data = [r for r in rows if r["arm"] == arm]
            assert sorted(int(r["seed"]) for r in data) == s["seeds"]
            for r in data:
                done.remove((arm, int(r["seed"])))
            if t == "p1a":
                reference = (record["pr_auc_mean"], record["f1_mean"])
            else:
                reference = (record["bins_acc_mean"][2],record["bins_f1_mean"][2])
                assert all(record[k] == v for k, v in old["p1b_arms"][arm].items())
            for col, ref in zip(cols, reference):
                assert abs(statistics.mean(float(r[col]) for r in data) - ref) <= 1.1e-5
    assert not done
    for tail in ("P1_PhysMLP", "P1_DualMP"):
        assert s["p1a_paired_cluster_bootstrap_95ci"]["P1_DualQKV_vs_"+tail]["pr_auc_diff"]["ci95_lo"] > 0
    assert s["p2_recommended_fine_backbone"] == "P1_Dual_QKV"
    assert s["p1b_best_event_arm"] == "E3_Clock_BlockNAR"
    for comp in ("far_acc_diff", "far_macro_f1_diff"):
        assert a["vs_persistence"]["E3_Clock_BlockNAR"][comp]["ci95_lo"] > 0
        assert s["p1b_paired_scene_bootstrap_95ci"]["E3_vs_E0"][comp]["ci95_lo"] > 0
    assert s["p1b_arms"]["E3_Clock_BlockNAR"]["collapse_strict_out_of_5"] == 0
    print("PASS 31 cloud digests, 55 distinct jobs, 30 causal + 25 reused, 8 releases, 11 arm means, E3 vs persistence & E0")


if __name__ == "__main__":
    main()
