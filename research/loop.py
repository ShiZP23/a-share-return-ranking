"""Automated research queue executor (resumable, crash-isolated, Val-only selection)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research.registry import ExperimentRegistry
from research.runner import SharedDatasetCache, run_experiment
from research.schemas import ExperimentSpec


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an automated research hypothesis queue.")
    parser.add_argument("--queue", type=Path, required=True, help="Path to JSON list of experiment specs.")
    parser.add_argument("--max-runs", type=int, default=0, help="Max experiments to execute this session (0 = all).")
    parser.add_argument("--force", action="store_true", help="Re-run exp_ids even if already in registry.")
    parser.add_argument("--threads", type=int, default=0, help="Limit PyTorch CPU threads for lower laptop heat (0 = default).")
    args = parser.parse_args()

    if args.threads > 0:
        import torch
        torch.set_num_threads(args.threads)
        print(f"[Config] Limited PyTorch CPU threads to {args.threads}", flush=True)

    raw_specs = json.loads(args.queue.read_text(encoding="utf-8"))
    specs = [ExperimentSpec.from_dict(item) for item in raw_specs]

    registry = ExperimentRegistry()
    done_ids = set() if args.force else registry.completed_ids()

    pending = [s for s in specs if s.exp_id not in done_ids]
    if args.max_runs > 0:
        pending = pending[: args.max_runs]

    if not pending:
        print("All experiments in queue are already completed. Nothing to run.")
        return

    print(f"=== Automated Research Loop: {len(pending)} pending experiment(s) from {args.queue.name} ===", flush=True)
    cache = SharedDatasetCache()

    for idx, spec in enumerate(pending, start=1):
        print(f"\n[{idx}/{len(pending)}] Dispatching {spec.exp_id}...", flush=True)
        run_experiment(spec, cache, registry)

    champ = registry.current_champion()
    print("\n" + "=" * 95)
    if champ:
        print(
            f"CURRENT VAL CHAMPION: {champ['exp_id']} | "
            f"Val Rank-IC = {champ['val_rank_ic']:+.4f} (±{champ['val_rank_ic_seed_std']:.4f}) | "
            f"ICIR = {champ['val_icir']:+.3f} | MSE = {champ['val_mse']:.4e} | L-S = {champ['val_ls_bps']:+.1f} bps/d"
        )
    print(f"Leaderboard : {registry.leaderboard_path}")
    print(f"Research Log: {registry.log_md_path}")
    print(f"Progress Fig: {registry.progress_plot_path}")
    print("Note: Held-out TEST metrics remain LOCKED. Use `research/test_vault.py` only at milestone checkpoints.")
    print("=" * 95)


if __name__ == "__main__":
    main()
