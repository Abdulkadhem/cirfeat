"""Sequence-clustered bootstrap CI for the per-rho paired AUC@10 delta.

Scope: full 116-sequence severity-5 evaluation (n=5,800 pairs). Reported in the
manuscript's residual-scale subsection as complementary evidence for the
rho=0.25 operating point; the strict-88 result in Table I remains the
prespecified confirmatory test.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["sequence", "target_index", "corruption", "severity"]
BOOTSTRAP_DRAWS = 5000
RANDOM_SEED = 20260727


def per_row_auc(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    frame["auc10"] = np.clip(1 - frame["corner_error"] / 10, 0, 1).fillna(0)
    return frame.groupby(KEY, as_index=False)["auc10"].mean()


def main() -> None:
    xf = per_row_auc(ROOT / "outputs/vast_full_sharded/baseline/xfeat_full_gate.csv")
    xf = xf.rename(columns={"auc10": "xf_auc"})

    rng = np.random.default_rng(RANDOM_SEED)
    print(f"{'rho':>6}  {'n':>5}  {'delta':>10}  {'CI95 low':>10}  {'CI95 high':>10}")
    for alpha_tag, rho_label in [("025", "0.25"), ("050", "0.50"),
                                  ("075", "0.75"), ("100", "1.00")]:
        seed_frames = []
        for seed_csv in sorted(glob.glob(str(
            ROOT / f"outputs/vast_scale_calibration_20260727/evaluation/"
                   f"alpha_{alpha_tag}/seed*/cirfeat_frequency_gated_full_gate.csv"
        )))[:3]:
            seed_frames.append(per_row_auc(Path(seed_csv)))
        cand = seed_frames[0][KEY].copy()
        cand["c_auc"] = np.mean(
            [frame["auc10"].values for frame in seed_frames], axis=0
        )
        joined = cand.merge(xf, on=KEY, how="inner")
        sev5 = joined[joined["severity"] == 5]
        delta = (sev5["c_auc"] - sev5["xf_auc"]).to_numpy()
        seqs = sev5["sequence"].to_numpy()
        unique_seqs = np.unique(seqs)
        boot = np.empty(BOOTSTRAP_DRAWS)
        for draw in range(BOOTSTRAP_DRAWS):
            pick = rng.choice(unique_seqs, size=len(unique_seqs), replace=True)
            boot[draw] = np.concatenate([delta[seqs == s] for s in pick]).mean()
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{rho_label:>6}  {len(sev5):>5}  {delta.mean():>+.5f}  "
              f"{lo:>+.5f}  {hi:>+.5f}")


if __name__ == "__main__":
    main()
