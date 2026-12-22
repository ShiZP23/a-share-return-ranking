"""Step 4: Aggregate all tabular & neural baseline results into a unified comparison table & plot."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RESULTS_DIR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    tab_path = RESULTS_DIR / "baseline_tabular_summary.json"
    nn_path = RESULTS_DIR / "baseline_nn_summary.json"

    combined = {}
    if tab_path.exists():
        combined.update(json.loads(tab_path.read_text(encoding="utf-8")))
    if nn_path.exists():
        combined.update(json.loads(nn_path.read_text(encoding="utf-8")))

    rows = []
    for name, splits in combined.items():
        rows.append(
            {
                "model": name,
                "train_ic": splits["train"]["mean_rank_ic"],
                "val_ic": splits["val"]["mean_rank_ic"],
                "test_ic": splits["test"]["mean_rank_ic"],
                "test_icir": splits["test"]["rank_icir"],
                "test_win": splits["test"]["rank_ic_win_rate"],
                "val_mse": splits["val"]["mse"],
                "test_mse": splits["test"]["mse"],
                "test_ls_bps": splits["test"]["ls_daily_bps"],
            }
        )

    df = pd.DataFrame(rows).sort_values("test_ic", ascending=False).reset_index(drop=True)
    df.to_csv(RESULTS_DIR / "all_baselines_comparison.csv", index=False)

    print(df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    # Comparison bar chart (Val vs Test Rank-IC + official showcase line)
    plot_df = df[df["model"] != "Zero_Baseline"].iloc[::-1]
    y = np.arange(len(plot_df))
    h = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.barh(y + h / 2, plot_df["val_ic"], height=h, label="Val Rank-IC", color="#f58518", alpha=0.88)
    ax.barh(y - h / 2, plot_df["test_ic"], height=h, label="Test Rank-IC", color="#2ca02c", alpha=0.92)
    ax.axvline(0.0, color="black", linewidth=0.8)

    for yi, tic in zip(y, plot_df["test_ic"]):
        ax.text(max(tic, 0) + 0.0012, yi - h / 2, f"{tic:+.4f}", va="center", fontsize=8.5, color="#1a6b1a", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["model"], fontsize=9.5)
    ax.set_xlabel("Daily Mean Rank-IC")
    ax.set_title("Phase-1 Baselines & Ablations: Val vs Test Daily Mean Rank-IC")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(-0.015, max(plot_df["val_ic"].max(), plot_df["test_ic"].max()) + 0.016)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "all_baselines_comparison.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved unified comparison table & plot to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
