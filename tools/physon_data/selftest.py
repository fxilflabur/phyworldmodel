import numpy as np

from .sim_backend import PhysicsParams, ProvisionalAnalyticBackend
from .train import stratified_split


def main():
    backend = ProvisionalAnalyticBackend()
    for mode in ("free", "spring", "rigid"):
        result = backend.simulate(PhysicsParams(mode, 18.0, 0.1, 1.8, 0.2, 0.4, 1.1, 0.9), seed=1)
        assert len(result["frames"]) == 8
        gaps = [f["gap_m"] for f in result["frames"]]
        assert all(np.isfinite(gaps))
        if mode == "free":
            assert result["link_truth"]["stiffness_n_m"] == 0
    labels = np.array([0] * 16 + [1] * 16 + [2] * 16)
    split = stratified_split(labels)
    assert len(split[0]) + len(split[1]) + len(split[2]) == 48
    print("PASS: simulator and split selftest")


if __name__ == "__main__":
    main()
