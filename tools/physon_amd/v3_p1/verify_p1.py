"""Offline independent verification for Physon-AMD v0.3 P1 (P1-A Fine + P1-B Event)."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES_DIR = ROOT / "results/amd_v03_p1"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    sums_p = RES_DIR / "SHA256SUMS"
    assert sums_p.is_file(), "Missing results/amd_v03_p1/SHA256SUMS"
    checked = 0
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel
        assert target.is_file(), f"Missing archived file: {rel}"
        assert sha256(target) == expected, f"SHA256 mismatch on {rel}"
        checked += 1

    s = json.loads((RES_DIR / "p1_summary.json").read_text(encoding="utf-8"))
    assert s["astra_calls"] == 0
    assert s["seeds"] == [42, 43, 44, 45, 46]

    q = json.loads((RES_DIR / "p1_queue.json").read_text(encoding="utf-8"))
    assert q["failed_workers"] == []
    assert len(q["jobs"]) == 55 and all(j["status"] == "done" for j in q["jobs"])

    leased = set()
    for wi in range(q["n_workers"]):
        lk = json.loads((RES_DIR / f"state/p1-w{wi}/lock.json").read_text(encoding="utf-8"))
        rl = json.loads((RES_DIR / f"state/p1-w{wi}/release.json").read_text(encoding="utf-8"))
        assert rl["code"] == 0 and float(rl["seconds"]) > 0.0
        leased.add(lk["gpu"])
    assert len(leased) == q["n_workers"]

    # Recompute gates independently from archived JSON
    dqkv = s["p1a_arms"]["P1_Dual_QKV"]
    b_p1_p0 = s["p1a_paired_cluster_bootstrap_95ci"]["P1_DualQKV_vs_P0_L2"]
    g1 = bool(
        b_p1_p0["pr_auc_diff"]["ci95_lo"] > 0.0
        and b_p1_p0["f1_diff"]["ci95_lo"] > 0.0
        and b_p1_p0["cal_nll_diff"]["ci95_hi"] < 0.0
        and dqkv["raw_nll_mean"] < 0.035718
        and dqkv["raw_ece_mean"] < 0.005
        and dqkv["coupling_viol_max"] == 0.0
    )

    def ev_ok(arm_name, bkey):
        m = s["p1b_arms"][arm_name]
        b = s["p1b_paired_scene_bootstrap_95ci"][bkey]
        return bool(
            m["collapse_strict_out_of_5"] == 0
            and m["bins_acc_mean"][2] > m["persistence_bins_acc"][2]
            and b["far_acc_diff"]["ci95_lo"] > 0.0
            and b["far_macro_f1_diff"]["ci95_lo"] > 0.0
        )

    g3 = bool(ev_ok("E2_Clock_HardAR", "E2_vs_E0") or ev_ok("E3_Clock_BlockNAR", "E3_vs_E0"))
    g4 = bool(len(leased) == q["n_workers"] and q["failed_workers"] == [])
    recomputed = dict(
        G_P1_1_fine_beats_p0_and_calibrated=g1,
        G_P1_3_event_zero_collapse_and_beats_e0=g3,
        G_P1_4_multigpu_efficiency_and_zero_astra=g4,
    )
    assert recomputed == s["gates"], f"Gate mismatch: {recomputed} vs {s['gates']}"
    assert s["verdict"] == ("RELEASE_TO_P2" if all(recomputed.values()) else "STOP")

    def nrows(rel):
        with (RES_DIR / rel).open(encoding="utf-8-sig", newline="") as f:
            return len(list(csv.DictReader(f)))

    assert nrows("p1a_fine_comparison.csv") == 6
    assert nrows("p1a_per_seed.csv") == 30
    assert nrows("p1a_cluster_bootstrap.csv") == 9
    assert nrows("p1b_event_comparison.csv") == 5
    assert nrows("p1b_per_seed.csv") == 25
    assert nrows("p1b_scene_bootstrap.csv") == 7

    eff = s["efficiency"]
    print(
        f"PASS physon_amd_v03_p1 offline verify: {checked} SHA256 files, "
        f"verdict={s['verdict']}, fine_ruling={s['p1a_graph_ruling']}, "
        f"p2_fine={s['p2_recommended_fine_backbone']}, best_event={s['p1b_best_event_arm']}, "
        f"wall={eff['cluster_wall_s']:.1f}s ({eff['n_workers_gpus']} GPUs), astra=0"
    )


if __name__ == "__main__":
    main()
