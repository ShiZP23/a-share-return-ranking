"""Experiment registry, Val-only Champion tracking, Markdown leaderboard & trajectory plots."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.config import OUTPUT_DIR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .schemas import ExperimentRecord


RESEARCH_DIR = OUTPUT_DIR / "research"
REGISTRY_PATH = RESEARCH_DIR / "registry.jsonl"
PREDS_ROOT = RESEARCH_DIR / "predictions"
VAULT_LOG_PATH = RESEARCH_DIR / "test_vault_audit.jsonl"
LEADERBOARD_PATH = RESEARCH_DIR / "LEADERBOARD.md"
LOG_MD_PATH = RESEARCH_DIR / "RESEARCH_LOG.md"
PROGRESS_PLOT_PATH = RESEARCH_DIR / "progress_curve.png"


def compute_selection_score(val_rank_ic: float, val_icir: float, val_mse: float) -> float:
    """Val-only composite objective: primarily Val Rank-IC + small ICIR stability bonus - MSE guard.

    Zero Test-set information is ever used in model selection.
    """
    mse_penalty = max(0.0, (val_mse - 6.0e-4) * 50.0)
    return float(val_rank_ic + 0.03 * val_icir - mse_penalty)


class ExperimentRegistry:
    """Append-only experiment ledger with automatic keep/promote/discard logic."""

    def __init__(self, research_dir: Path = RESEARCH_DIR) -> None:
        self.research_dir = research_dir
        self.registry_path = research_dir / "registry.jsonl"
        self.preds_root = research_dir / "predictions"
        self.leaderboard_path = research_dir / "LEADERBOARD.md"
        self.log_md_path = research_dir / "RESEARCH_LOG.md"
        self.progress_plot_path = research_dir / "progress_curve.png"
        self.research_dir.mkdir(parents=True, exist_ok=True)
        self.preds_root.mkdir(parents=True, exist_ok=True)

    def load_all(self) -> List[Dict]:
        if not self.registry_path.exists():
            return []
        rows = []
        with open(self.registry_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def completed_ids(self) -> set[str]:
        return {r["exp_id"] for r in self.load_all() if r.get("status") != "FAILED"}

    def current_champion(self) -> Optional[Dict]:
        valid = [r for r in self.load_all() if r.get("status") in ("PROMOTED", "KEPT")]
        if not valid:
            return None
        return max(valid, key=lambda r: r.get("selection_score", -1e9))

    def current_family_champion(self, family: str) -> Optional[Dict]:
        valid = [r for r in self.load_all() if r.get("status") != "FAILED" and r.get("family") == family]
        if not valid:
            return None
        return max(valid, key=lambda r: r.get("selection_score", -1e9))

    def judge_candidate(
        self,
        val_rank_ic: float,
        val_icir: float,
        val_mse: float,
        family: str = "",
        min_delta: float = 0.0005,
    ) -> Tuple[str, str, float]:
        """Decide PROMOTED / KEPT / DISCARDED strictly using Val metrics.

        Always preserves the top model of each model family as KEPT so cross-family
        ensembling retains genuine structural diversity (e.g., Ridge + GBDT + NN).
        """
        score = compute_selection_score(val_rank_ic, val_icir, val_mse)
        champ = self.current_champion()
        if champ is None:
            return "PROMOTED", "Initial champion established on Val.", score

        champ_score = float(champ["selection_score"])
        champ_ic = float(champ["val_rank_ic"])
        delta_score = score - champ_score
        delta_ic = val_rank_ic - champ_ic

        if delta_score >= min_delta:
            return (
                "PROMOTED",
                f"New Val champion! Score {score:+.5f} (Δ={delta_score:+.5f}), Val IC {val_rank_ic:+.4f} (Δ={delta_ic:+.4f}).",
                score,
            )

        fam_champ = self.current_family_champion(family) if family else None
        if family and (fam_champ is None or score > float(fam_champ["selection_score"])) and val_rank_ic > 0.03 and val_mse <= 6.2e-4:
            return (
                "KEPT",
                f"New `{family}` family champion (Val IC {val_rank_ic:+.4f}, ICIR {val_icir:+.3f}); kept for diverse ensembling.",
                score,
            )

        if val_rank_ic >= champ_ic - 0.0040 and val_mse <= 6.2e-4:
            return (
                "KEPT",
                f"Competitive diverse model (Val IC {val_rank_ic:+.4f}, Δ={delta_ic:+.4f}); kept for ensembling & analysis.",
                score,
            )
        return (
            "DISCARDED",
            f"Below Val threshold (Val IC {val_rank_ic:+.4f}, Δ={delta_ic:+.4f}, MSE={val_mse:.2e}).",
            score,
        )

    def append(self, record: ExperimentRecord) -> None:
        with open(self.registry_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        self.render_reports()

    def render_reports(self) -> None:
        rows = self.load_all()
        if not rows:
            return
        df = pd.DataFrame(rows)

        # 1. Render LEADERBOARD.md (sorted by Val selection_score)
        valid_df = df[df["status"] != "FAILED"].sort_values("selection_score", ascending=False)
        lines = [
            "# Automated Research Leaderboard (Val-Only Selection | Test Vault Locked)",
            "",
            "> **Anti-Overfitting Rule**: All rankings and PROMOTED/KEPT/DISCARDED decisions below are computed **strictly on Validation (`2025-01 ~ 2025-04`)**.",
            "> Test set metrics remain locked until explicit milestone unlock via `python project/research/test_vault.py`.",
            "",
            "| Rank | Exp ID | Status | Track | Family | Features | Val Rank-IC (±seed) | Val ICIR | Val Win | Val MSE | Val L-S (bps/d) | Score | Time(s) |",
            "| :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for rank, (_, r) in enumerate(valid_df.iterrows(), start=1):
            lines.append(
                f"| {rank} | `{r['exp_id']}` | **{r['status']}** | {r['track']} | {r['family']} | {r['feature_set']} "
                f"| `{r['val_rank_ic']:+.4f}` (±{r['val_rank_ic_seed_std']:.4f}) "
                f"| `{r['val_icir']:+.3f}` | {r['val_win_rate']*100:.1f}% "
                f"| `{r['val_mse']:.2e}` | `{r['val_ls_bps']:+.1f}` "
                f"| `{r['selection_score']:+.4f}` | {r['duration_sec']:.1f} |"
            )
        self.leaderboard_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # 2. Render chronological RESEARCH_LOG.md
        log_lines = [
            "# Chronological Research Iteration Log",
            "",
            f"Total recorded runs: **{len(df)}** | Promoted: **{(df['status']=='PROMOTED').sum()}** | Kept: **{(df['status']=='KEPT').sum()}** | Discarded: **{(df['status']=='DISCARDED').sum()}**",
            "",
        ]
        for idx, (_, r) in enumerate(df.iterrows(), start=1):
            log_lines.append(f"## #{idx:02d} `{r['exp_id']}` — [{r['status']}]")
            log_lines.append(f"- **Time**: {r['timestamp']} ({r['duration_sec']:.1f}s) | **Track**: `{r['track']}` | **Family**: `{r['family']}` (`{r['feature_set']}`, target=`{r['target_mode']}`)")
            log_lines.append(f"- **Hypothesis**: {r['hypothesis']}")
            if r["status"] == "FAILED":
                log_lines.append(f"- **Error**: `{r.get('error_msg', 'Unknown')}`")
            else:
                log_lines.append(
                    f"- **Result**: Val Rank-IC = **`{r['val_rank_ic']:+.4f}`** (±{r['val_rank_ic_seed_std']:.4f}), "
                    f"ICIR = `{r['val_icir']:+.3f}`, MSE = `{r['val_mse']:.4e}`, L-S = `{r['val_ls_bps']:+.1f}` bps/d | "
                    f"Train IC = `{r['train_rank_ic']:+.4f}`"
                )
                log_lines.append(f"- **Decision**: {r['decision_reason']}")
            log_lines.append("")
        self.log_md_path.write_text("\n".join(log_lines), encoding="utf-8")

        # 3. Render progress_curve.png
        ok = df[df["status"] != "FAILED"].reset_index(drop=True)
        if len(ok) >= 1:
            xs = np.arange(1, len(ok) + 1)
            val_ics = ok["val_rank_ic"].to_numpy(dtype=np.float64)
            best_so_far = np.maximum.accumulate(val_ics)

            fig, ax = plt.subplots(figsize=(10.5, 4.8))
            color_map = {"PROMOTED": "#2ca02c", "KEPT": "#1f77b4", "DISCARDED": "#999999"}
            colors = [color_map.get(s, "#666666") for s in ok["status"]]

            ax.plot(xs, best_so_far, color="#2ca02c", linewidth=2.2, label="Running Val Champion IC")
            ax.scatter(xs, val_ics, c=colors, s=75, zorder=5, edgecolors="black", linewidths=0.6)

            promo_idx = 0
            promo_offsets = [(18, -22), (24, 6), (8, 9), (-16, -24), (-12, 9), (0, 9), (-34, -24), (0, 9)]
            for x_i, y_i, eid, st in zip(xs, val_ics, ok["exp_id"], ok["status"]):
                if st == "PROMOTED":
                    dx, dy = promo_offsets[promo_idx % len(promo_offsets)]
                    promo_idx += 1
                    short_id = eid[:22] + ("…" if len(eid) > 22 else "")
                    ax.annotate(
                        f"{short_id}\n({y_i:+.4f})",
                        (x_i, y_i),
                        textcoords="offset points",
                        xytext=(dx, dy),
                        ha="center",
                        fontsize=7.2,
                        fontweight="bold",
                        color="#1a6b1a",
                        arrowprops={"arrowstyle": "-", "color": "#2ca02c", "lw": 0.6, "alpha": 0.6},
                    )

            ax.axhline(0.0567, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.8, label="Official Example Val IC (+0.0567)")
            ax.set_xlabel("Experiment Iteration #")
            ax.set_ylabel("Validation Daily Mean Rank-IC")
            ax.set_title("Automated Research Progress (Val-Only Selection, Test Vault Locked)")
            ax.set_xticks(xs if len(xs) <= 30 else np.arange(2, len(ok) + 1, 2))
            ax.set_ylim(min(val_ics.min(), 0.0567) - 0.005, val_ics.max() + 0.006)
            ax.grid(alpha=0.25)
            ax.legend(loc="lower right", fontsize=8.5)
            plt.tight_layout()
            fig.savefig(self.progress_plot_path, dpi=160)
            plt.close(fig)
