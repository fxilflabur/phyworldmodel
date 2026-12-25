"""Offline independent verification for Physon-AMD v0.3 P0."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # phyworldmodel repo root
RES_DIR = ROOT / "results/amd_v03_p0"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    sums_p = RES_DIR / "SHA256SUMS"
    assert sums_p.is_file(), "Missing results/amd_v03_p0/SHA256SUMS"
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

    s = json.loads((RES_DIR / "p0_summary.json").read_text(encoding="utf-8"))
    assert s["astra_calls"] == 0
    assert s["seeds"] == [42, 43, 44, 45, 46]

    q = json.loads((RES_DIR / "p0_queue.json").read_text(encoding="utf-8"))
    assert q["failed_workers"] == []
    assert len(q["jobs"]) == 25 and all(j["status"] == "done" for j in q["jobs"])

    leased = set()
    for wi in range(q["n_workers"]):
        lk = json.loads((RES_DIR / f"state/p0-w{wi}/lock.json").read_text(encoding="utf-8"))
        rl = json.loads((RES_DIR / f"state/p0-w{wi}/release.json").read_text(encoding="utf-8"))
        assert rl["code"] == 0 and float(rl["seconds"]) > 0.0
        leased.add(lk["gpu"])
    assert len(leased) == q["n_workers"]

    audit = s["data_audit"]
    boot = s["paired_cluster_bootstrap_95ci"]
    g1 = bool(
        audit["n_scenes"] == 1024
        and audit["all_finite"]
        and audit["max_abs_pos"] < 35.0
        and audit["leak_free_verified"]
        and audit["frac_scenes_with_breaks"] >= 0.95
        and audit["paired_mat_mean_iou"] < 0.70
        and all(0.90 <= v["iou_ratio_same_over_diff"] <= 1.10 and abs(v["same_bcrit_mean_corr"]) < 0.01 for v in audit["by_batch_size"].values())
    )
    g2 = bool(
        len(q["jobs"]) == 25
        and all(j["status"] == "done" for j in q["jobs"])
        and boot["Oracle_vs_L4"]["pr_auc_diff"]["ci95_lo"] > 0.0
        and boot["Oracle_vs_L3"]["pr_auc_diff"]["ci95_lo"] > 0.0
    )
    g4 = bool(len(leased) == q["n_workers"] and q["failed_workers"] == [])
    recomputed = dict(
        G_P0_1_leak_free_1024_data=g1,
        G_P0_2_ladder_protocol_and_oracle=g2,
        G_P0_4_multigpu_efficiency_and_zero_astra=g4,
    )
    assert recomputed == s["gates"], f"Gate mismatch: {recomputed} vs {s['gates']}"
    assert s["verdict"] == ("RELEASE_TO_P1" if all(recomputed.values()) else "STOP")

    def nrows(rel):
        with (RES_DIR / rel).open(encoding="utf-8-sig", newline="") as f:
            return len(list(csv.DictReader(f)))

    assert nrows("p0_ladder_comparison.csv") == 6
    assert nrows("p0_per_seed.csv") == 26
    assert nrows("p0_cluster_bootstrap.csv") == 8

    eff = s["efficiency"]
    print(
        f"PASS physon_amd_v03_p0 offline verify: {checked} SHA256 files, "
        f"verdict={s['verdict']}, ruling={s['v02_claim1_ruling']}, "
        f"next={s['p1_recommended_backbone']}, wall={eff['cluster_wall_s']:.1f}s ({eff['n_workers_gpus']} GPUs), astra=0"
    )


if __name__ == "__main__":
    main()
