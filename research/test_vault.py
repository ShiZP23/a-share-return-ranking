"""Test-Set Vault: explicit, audited, one-way evaluation of Val-selected champions on held-out Test."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from research.registry import ExperimentRegistry, RESEARCH_DIR, VAULT_LOG_PATH
from src.metrics import compute_daily_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Unlock held-out Test metrics for selected Val champions.")
    parser.add_argument("--exp-ids", nargs="*", default=None, help="Explicit exp_ids to evaluate on Test.")
    parser.add_argument("--top-k", type=int, default=3, help="Evaluate top-K Val models when --exp-ids is omitted.")
    parser.add_argument("--reason", type=str, default="Milestone evaluation", help="Audit reason for Test unlock.")
    args = parser.parse_args()

    registry = ExperimentRegistry()
    rows = [r for r in registry.load_all() if r.get("status") != "FAILED"]
    if not rows:
        print("No completed experiments in registry.")
        return

    by_id = {r["exp_id"]: r for r in rows}
    if args.exp_ids:
        target_ids: List[str] = args.exp_ids
    else:
        ranked = sorted(rows, key=lambda r: r["selection_score"], reverse=True)
        target_ids = [r["exp_id"] for r in ranked[: args.top_k]]

    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_lines = [
        "# Held-Out Test Vault Evaluation Report",
        "",
        f"- **Unlocked At**: {ts}",
        f"- **Audit Reason**: {args.reason}",
        f"- **Evaluated Candidates** (strictly chosen via Val-only selection): `{', '.join(target_ids)}`",
        "",
        "| Exp ID | Family | Val Rank-IC | **Test Rank-IC** | Test ICIR | Test Win | Test MSE | Test L-S (bps/d) | Test Sharpe |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    audit_entries = []
    print("=" * 112)
    print(f"TEST VAULT UNLOCK [{ts}] — Reason: {args.reason}")
    print("=" * 112)

    for eid in target_ids:
        if eid not in by_id:
            print(f"  [WARN] exp_id '{eid}' not found in registry, skipping.")
            continue
        rec = by_id[eid]
        p_path = registry.preds_root / eid / "preds_test.parquet"
        if not p_path.exists():
            print(f"  [WARN] Missing test predictions for '{eid}': {p_path}")
            continue

        tdf = pd.read_parquet(p_path)
        tm, _ = compute_daily_metrics(tdf, pred_col="pred", target_col="target_log_ret")
        print(
            f"[{eid:28s}] Val IC={rec['val_rank_ic']:+.4f} -> "
            f"TEST Rank-IC={tm['mean_rank_ic']:+.4f} (ICIR={tm['rank_icir']:+.3f}, Win={tm['rank_ic_win_rate']*100:4.1f}%) | "
            f"MSE={tm['mse']:.4e} | L-S={tm['ls_daily_bps']:+5.1f}bps/d (SR={tm['ls_sharpe_ann']:+.2f})"
        )
        report_lines.append(
            f"| `{eid}` | {rec['family']} | `{rec['val_rank_ic']:+.4f}` | **`{tm['mean_rank_ic']:+.4f}`** "
            f"| `{tm['rank_icir']:+.3f}` | {tm['rank_ic_win_rate']*100:.1f}% | `{tm['mse']:.3e}` "
            f"| `{tm['ls_daily_bps']:+.1f}` | `{tm['ls_sharpe_ann']:+.2f}` |"
        )
        audit_entries.append({"timestamp": ts, "reason": args.reason, "exp_id": eid, "val_ic": rec["val_rank_ic"], "test_metrics": tm})

    print("=" * 112)

    with open(VAULT_LOG_PATH, "a", encoding="utf-8") as f:
        for entry in audit_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    report_path = RESEARCH_DIR / "TEST_VAULT_REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Saved audited Test Vault report to {report_path}")


if __name__ == "__main__":
    main()
